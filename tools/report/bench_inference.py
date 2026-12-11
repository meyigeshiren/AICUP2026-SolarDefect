"""Measure inference time and peak GPU memory of every model in the final system on the full test set.

Scope: the final submission was built step by step (docs/PIPELINE.md), not by one script, so there is no
single end-to-end command to time. This script re-runs, on all 696 EO and 696 IR test images, every
inference call that the final submission depends on, with the settings of the script that made it, and
times each one. The sum is the cost of all model inference plus the official pipeline and the CPU
multi-view registration. Rule-based post-processing between steps and the final merge are not part of it;
their CPU time is measured separately by reproduce/replay_final.sh (README 7). Outputs are discarded.

Per stage it records (seconds and MiB are written unrounded):
  load_s / infer_s      wall time for model loading and for inference (image reading and pre/post-processing
                        included; CUDA is synchronised at both boundaries). First-call initialisation inside
                        predict() counts as inference (cold start, as in the original runs).
  load_peak_mb / infer_peak_mb / peak_mb   peak GPU memory of this process and its children during loading,
                        during inference and over the whole stage, sampled from NVML every 20 ms (includes the
                        CUDA context); null when no reading fell in that phase. samples / sample_errors tell how
                        many readings they are based on
  torch_peak_mb         torch.cuda.max_memory_reserved of this process (null for subprocess stages)
Subprocess stages (official, pairs) cannot separate loading from inference: their whole time is reported as
infer_s (interpreter start-up and model loading included) and load_s is null.
The summary gives totals over the stages that ran; the per-image averages are filled in only when every
stage ran (complete: true).

Stages and the scripts they mirror. Each detector is loaded, run and released before the next one; the
classifiers of one ensemble are loaded together and stay resident while it runs, as in the original scripts.
  ir_stage1     scripts/ir_fusion_candidate.py  detector.pt at 640 and 960, IR_all.pt (batch 16) + thermal model
  ir_l960       ir_yolo11l_seg_960_all at 960 through src/infer.py run(), the raw input of scripts/swap_ir_geometry.py
  ir_cls_r1/r2/r3  scripts/test_track_pseudo.py relabel  classifier ensembles, batch 32, on the IR
                polygons of the final submission (the IR geometry is unchanged since S6)
  ir_cls_s11    scripts/score_ir_detector_crops.py  nine classifiers, batch 32, same polygons
  eo_new        scripts/lab_eo_test_raw.py  zoom / transplant / testbg YOLO11m-seg at 1280
  eo_outline    E5 outline teacher at 1280 through src/infer.py run()
  eo_mask_tta   scripts/panel_mask_fusion.py  geometry teacher at 1280, original + horizontal flip
                (conf 0.25 as in that script; the other detectors use run()'s conf 0.05)
  official      official pipeline.py, timed in three calls: ir-norm detect dets (PRB-FPN), sft-data
                (candidate sentences from the training labels), submit (Qwen root-cause text)
  pairs         scripts/multiview_pairs.py (CPU; time per EO+IR frame pair)
Besides --out, the script writes extracted stage-1 inputs, the official work folder, pairs.json and two
logs under --workdir.
"""
import argparse
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import threading
import time

HERE = Path(__file__).resolve()
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts')]

R = 'release'
CLS = {
    'ir_cls_r1': [f'ir_cls_round1_tiny_s{i}.pt' for i in range(3)],
    'ir_cls_r2': [f'ir_cls_round2_tiny_s{i}.pt' for i in range(3)],
    'ir_cls_r3': [f'ir_cls_round3_tiny{i}.pt' for i in range(3)] + [f'ir_cls_round3_small{i}.pt' for i in range(2)],
    # S11 scores every IR polygon with nine checkpoints (scripts/score_ir_detector_crops.py): the three
    # all-data base classifiers without pseudo-labels and the six third-round classifiers.
    'ir_cls_s11': [f'ir_cls_base_all_seed{i}.pt' for i in range(3)] + [f'ir_cls_round3_tiny{i}.pt' for i in range(3)]
                  + [f'ir_cls_round3_small{i}.pt' for i in range(3)],
}
EO_NEW = ['eo_zoom_all_best.pt', 'eo_transplant_all_best.pt', 'eo_testbg_all_best.pt']
STAGES = ['ir_stage1', 'ir_l960', *CLS, 'eo_new', 'eo_outline', 'eo_mask_tta', 'official', 'pairs']
SUBPROCESS = {'official', 'pairs'}
EXPECTED_IMAGES = 696  # per modality
EXPECTED_POLYGONS = 28232  # valid IR polygons of the final submission


class GpuSampler:
    """Peak NVML memory of this process tree, per phase, sampled in a background thread."""

    def __init__(self, interval=0.02):
        import psutil
        import pynvml
        self.psutil, self.nvml, self.interval = psutil, pynvml, interval
        pynvml.nvmlInit()
        self.handles = [pynvml.nvmlDeviceGetHandleByIndex(i) for i in range(pynvml.nvmlDeviceGetCount())]
        self.phase = 'between'
        self.peak = {}
        self.samples = 0
        self.errors = 0
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.loop, daemon=True)

    def used(self):
        me = self.psutil.Process()
        pids = {me.pid} | {c.pid for c in me.children(recursive=True)}
        total = 0
        for h in self.handles:
            for p in self.nvml.nvmlDeviceGetComputeRunningProcesses(h):
                if p.pid in pids and p.usedGpuMemory:
                    total += p.usedGpuMemory
        return total

    def _sample(self):  # caller holds self.lock, so the phase cannot change while NVML is read
        try:
            value = self.used()
        except (self.psutil.Error, self.nvml.NVMLError):
            self.errors += 1
            return
        self.samples += 1
        self.peak[self.phase] = max(self.peak.get(self.phase, 0), value)

    def sample(self):
        with self.lock:
            self._sample()

    def switch(self, phase):
        """Take a closing reading for the current phase, then start the next one, in one critical section."""
        with self.lock:
            self._sample()
            self.phase = phase

    def peak_mb(self, *phases):
        values = [self.peak[p] for p in phases if p in self.peak]
        return max(values) / 2**20 if values else None

    def loop(self):
        while not self.stop.is_set():
            self.sample()
            time.sleep(self.interval)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join()
        self.sample()


def images(test_root, mod):
    paths = sorted((test_root / 'test' / mod / 'image').glob('*.jpg'))
    if len(paths) != EXPECTED_IMAGES:
        raise ValueError(f'Expected {EXPECTED_IMAGES} {mod} test images under {test_root}, found {len(paths)}')
    return paths


def sync():
    import torch
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def release_gpu():
    import gc
    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def ir_polygons(submission, paths):
    import cv2
    import numpy as np
    data = json.loads(submission.read_text(encoding='utf-8'))
    out = {}
    for path in paths:
        key = f'test/IR/image/{path.name}'
        if key not in data:
            raise KeyError(f'{key} missing from {submission}')
        out[path.name] = [o['points'] for o in data[key] if len(o['points']) > 2
                          and cv2.contourArea(np.float32(o['points'])) > 1]
    total = sum(map(len, out.values()))
    if total != EXPECTED_POLYGONS:
        raise ValueError(f'Expected {EXPECTED_POLYGONS} valid IR polygons, found {total}')
    return out


def stage_ir_stage1(a, clock):
    import zipfile
    import cv2
    import joblib
    import numpy as np
    from ultralytics import YOLO
    from infer import ModuleClassifier, run
    from thermal import ir_to_gray, module_features
    inputs = a.workdir / 'ir_fusion_candidate_stage' / 'inputs'
    if not inputs.is_dir():
        with zipfile.ZipFile(a.release / 'ir_fusion_stage1.zip') as z:
            z.extractall(a.workdir)
    paths = images(a.test_root, 'IR')
    with clock('load'):
        detector = YOLO(str(inputs / 'detector.pt'))
    with clock('infer'):
        raw = run(detector, paths, 'IR', conf=0.05, anomaly_thr=0.05, imgsz=640)
        run(detector, paths, 'IR', conf=0.05, anomaly_thr=0.05, imgsz=960)
    del detector
    release_gpu()  # as in ir_fusion_candidate.py, the detector is freed before the classifier is loaded
    with clock('load'):
        model = ModuleClassifier(inputs / 'IR_all.pt', 'IR')
        thermal = joblib.load(inputs / 'thermal.joblib')
    objects = 0
    with clock('infer'):
        for path in paths:
            polygons = [o['points'] for o in raw[path.stem]]
            if not polygons:
                continue
            image = cv2.imread(str(path))
            np.concatenate([model(image, polygons[j:j + 16])[:, 1] for j in range(0, len(polygons), 16)])
            thermal.predict_proba(module_features(ir_to_gray(image), polygons))
            objects += len(polygons)
    del model
    release_gpu()
    return {'images': len(paths), 'objects': objects}


def stage_detector(a, clock, weights, mod, imgsz):
    from ultralytics import YOLO
    from infer import run
    paths = images(a.test_root, mod)
    for w in weights:  # one script call per detector in the original runs
        with clock('load'):
            model = YOLO(str(a.release / w))
        with clock('infer'):
            run(model, paths, mod, conf=0.05, anomaly_thr=0.05, imgsz=imgsz)
        del model
        release_gpu()
    return {'images': len(paths), 'passes': len(weights)}


def stage_classifiers(a, clock, weights):
    import cv2
    import numpy as np
    from infer import ModuleClassifier
    paths = images(a.test_root, 'IR')
    polygons = ir_polygons(a.submission, paths)
    with clock('load'):
        models = [ModuleClassifier(a.release / w, 'IR') for w in weights]
    objects = 0
    with clock('infer'):
        for path in paths:
            polys = polygons[path.name]
            if not polys:
                continue
            image = cv2.imread(str(path))
            np.mean([np.concatenate([m(image, polys[j:j + 32])[:, 1:].sum(1) for j in range(0, len(polys), 32)])
                     for m in models], axis=0)
            objects += len(polys)
    del models
    release_gpu()
    return {'images': len(paths), 'objects': objects, 'models': len(weights)}


def stage_mask_tta(a, clock):
    import cv2
    from ultralytics import YOLO
    from panel_mask_fusion import soft_mask_predictor
    paths = images(a.test_root, 'EO')
    with clock('load'):
        model = YOLO(str(a.release / 'eo_geometry_teacher_seed42.pt'))
        predictor = soft_mask_predictor()
    with clock('infer'):
        for path in paths:
            img = cv2.imread(str(path))
            for view in (img, cv2.flip(img, 1)):
                model.predict(view, predictor=predictor, device=0, imgsz=1280, conf=0.25,
                              agnostic_nms=True, retina_masks=True, max_det=300, verbose=False)
    del model
    release_gpu()
    return {'images': len(paths), 'passes': 2}


def run_logged(a, command, cwd, log_name):
    env = dict(os.environ, PYTHONUNBUFFERED='1', HF_HUB_OFFLINE='1')
    with open(a.workdir / log_name, 'a') as log:
        log.write('$ ' + ' '.join(map(str, command)) + '\n')
        log.flush()
        subprocess.run([str(c) for c in command], cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)


def stage_official(a, clock):
    project = a.official / 'aicup_pv_baseline'
    work = a.workdir / 'official_work'
    if work.exists():
        raise FileExistsError(work)
    common = ['--reason-model', project / 'weights/qwen_reason', '--train-root', a.train_root / 'train',
              '--test-root', a.test_root / 'test', '--work', work, '--device', '0']
    parts = {}
    for name, steps in (('detect', ['ir-norm', 'detect', 'dets']), ('sft_data', ['sft-data']), ('submit', ['submit'])):
        start = time.perf_counter()
        with clock('infer'):
            run_logged(a, [sys.executable, '-u', project / 'pipeline.py', *steps, *common], project,
                       'official_pipeline.log')
        parts[name + '_s'] = time.perf_counter() - start
    if not (work / 'submission.json').is_file():
        raise FileNotFoundError(work / 'submission.json')
    n = len(images(a.test_root, 'EO')) + len(images(a.test_root, 'IR'))
    return {'images': n, **parts}


def stage_pairs(a, clock):
    out = a.workdir / 'pairs.json'
    if out.exists():
        raise FileExistsError(out)
    eo = [p.name for p in images(a.test_root, 'EO')]
    ir = [p.name for p in images(a.test_root, 'IR')]
    if eo != ir:  # multiview_pairs.py pairs EO and IR frames by file name
        raise ValueError(f'EO and IR test file names differ: {sorted(set(eo) ^ set(ir))[:5]}')
    with clock('infer'):
        run_logged(a, [sys.executable, ROOT / 'scripts' / 'multiview_pairs.py', '--eo', a.test_root / 'test/EO/image',
                       '--ir', a.test_root / 'test/IR/image', '--workers', a.workers, '--out', out], ROOT, 'pairs.log')
    return {'frame_pairs': len(eo)}


def run_stage(a, name):
    import torch
    times = {}
    sampler = GpuSampler()

    class Clock:
        def __init__(self, key):
            self.key = key

        def __enter__(self):
            sync()
            sampler.switch(self.key)
            self.t = time.perf_counter()

        def __exit__(self, *exc):
            sync()
            times[self.key] = times.get(self.key, 0.0) + time.perf_counter() - self.t
            sampler.switch('between')

    release_gpu()
    torch.cuda.reset_peak_memory_stats()
    with sampler:
        if name == 'ir_stage1':
            info = stage_ir_stage1(a, Clock)
        elif name == 'ir_l960':
            info = stage_detector(a, Clock, ['ir_yolo11l_seg_960_all_best.pt'], 'IR', 960)
        elif name in CLS:
            info = stage_classifiers(a, Clock, CLS[name])
        elif name == 'eo_new':
            info = stage_detector(a, Clock, EO_NEW, 'EO', 1280)
        elif name == 'eo_outline':
            info = stage_detector(a, Clock, ['eo_v25_outline_teacher.pt'], 'EO', 1280)
        elif name == 'eo_mask_tta':
            info = stage_mask_tta(a, Clock)
        elif name == 'official':
            info = stage_official(a, Clock)
        elif name == 'pairs':
            info = stage_pairs(a, Clock)
        else:
            raise ValueError(name)
    if name in SUBPROCESS:
        if 'load' in times:
            raise RuntimeError(f'{name} is a subprocess stage and cannot time loading separately')
        info['load_s'] = None
    else:
        info['load_s'] = times.get('load', 0.0)
    info['infer_s'] = times['infer']
    if 'images' in info:
        info['ms_per_image'] = 1000 * times['infer'] / info['images']
    if 'frame_pairs' in info:
        info['ms_per_frame_pair'] = 1000 * times['infer'] / info['frame_pairs']
    info['torch_peak_mb'] = None if name in SUBPROCESS else torch.cuda.max_memory_reserved() / 2**20
    info['load_peak_mb'] = sampler.peak_mb('load')
    info['infer_peak_mb'] = sampler.peak_mb('infer')
    info['peak_mb'] = sampler.peak_mb(*sampler.peak)
    info['samples'], info['sample_errors'] = sampler.samples, sampler.errors
    return info


def nvml_driver():
    import pynvml
    pynvml.nvmlInit()
    version = pynvml.nvmlSystemGetDriverVersion()
    return version.decode() if isinstance(version, bytes) else version


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--test-root', type=Path, required=True, help='folder that contains test/EO/image and test/IR/image')
    p.add_argument('--train-root', type=Path, help='folder that contains train/ (official stage only)')
    p.add_argument('--release', type=Path, default=ROOT / R, help='folder with the Release final-assets weights')
    p.add_argument('--submission', type=Path, default=ROOT / R / 'submission_final.json')
    p.add_argument('--official', type=Path, help='extracted official tutorial code (contains aicup_pv_baseline)')
    p.add_argument('--workdir', type=Path, required=True, help='scratch folder for extracted inputs and logs')
    p.add_argument('--workers', type=int, default=8, help='CPU workers for the pairs stage')
    p.add_argument('--stages', nargs='+', choices=STAGES, default=STAGES)
    p.add_argument('--threads', type=int, default=8, help='torch / OpenCV CPU threads')
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    for key in ('test_root', 'train_root', 'release', 'submission', 'official', 'workdir', 'out'):
        if getattr(a, key) is not None:
            setattr(a, key, getattr(a, key).resolve())
    if len(set(a.stages)) != len(a.stages):
        p.error('repeated stage')
    if a.out.exists():
        raise FileExistsError(a.out)
    if 'official' in a.stages and not (a.official and a.train_root):
        p.error('the official stage needs --official and --train-root')
    import cv2
    import torch
    import ultralytics
    if not torch.cuda.is_available():
        raise RuntimeError('A GPU is required')
    torch.set_num_threads(a.threads)
    cv2.setNumThreads(a.threads)
    a.workdir.mkdir(parents=True, exist_ok=True)
    report = {'environment': {
        'gpu': torch.cuda.get_device_name(0), 'driver': nvml_driver(), 'torch': torch.__version__,
        'cuda': torch.version.cuda, 'ultralytics': ultralytics.__version__, 'python': platform.python_version(),
        'cpu_affinity': len(os.sched_getaffinity(0)), 'threads': a.threads}, 'stages': {}}
    for name in a.stages:
        print('stage', name, flush=True)
        report['stages'][name] = run_stage(a, name)
        print(json.dumps(report['stages'][name]), flush=True)
        a.out.write_text(json.dumps(report, indent=2))
    stages = report['stages'].values()
    complete = sorted(a.stages) == sorted(STAGES)
    infer = sum(s['infer_s'] for s in stages)
    load = sum(s['load_s'] for s in stages if s['load_s'] is not None)
    peaks = [s['peak_mb'] for s in stages if s['peak_mb'] is not None]
    report['summary'] = {
        'complete': complete,
        'stages': list(a.stages),
        'test_images': 2 * EXPECTED_IMAGES,
        'frame_pairs': EXPECTED_IMAGES,
        'total_infer_s': infer,
        'total_load_s': load,  # in-process stages only; subprocess loading is inside their infer_s
        'timed_phases_s': infer + load,
        'ms_per_image_including_load': 1000 * (infer + load) / (2 * EXPECTED_IMAGES) if complete else None,
        'ms_per_frame_pair_including_load': 1000 * (infer + load) / EXPECTED_IMAGES if complete else None,
        'peak_gpu_mb': max(peaks) if peaks else None,
    }
    a.out.write_text(json.dumps(report, indent=2))
    print(json.dumps({k: round(v, 1) if isinstance(v, float) else v for k, v in report['summary'].items()}))


if __name__ == '__main__':
    main()
