"""Freeze development calibration or run the full IR candidate on an authorized GPU."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from evaluate import match, to_poly

DETECTOR_FLOOR = 0.5
OUTPUT_NAMES = {
    '640': 'submission_ir_fusion_v1.json',
    '512': 'submission_ir_resolution_512.json',
    '512-to-960': 'submission_ir_resolution_v2.json',
    '640-to-960': 'submission_ir_transfer_v3.json',
}
BASELINE_SHA = '0826c2b132f633d5347fefd01aa7473e5d50742ac021b8db98cf3e636e323709'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False), encoding='utf-8')


def logits(values):
    p = np.clip(values, 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def transfer_hotspots(geometry, recognition):
    """Assign recognition-size hotspot decisions to one-to-one 960-pixel polygon matches."""
    anomalies = [obj for obj in recognition if obj['label'] == 'hotspot']
    pairs = match([to_poly(obj['points']) for obj in anomalies],
                  [to_poly(obj['points']) for obj in geometry])
    promoted = {index for _, index in pairs}
    return [dict(obj, label='hotspot' if index in promoted else 'solar_panel')
            for index, obj in enumerate(geometry)]


OLD_DEVELOPMENT_COUNTS = {'hotspot': 26, 'solar_panel': 6, 'unmatched': 1}


def freeze(geometry, score_dir, output, expected=None):
    gt = read(geometry / 'validation_gt.json')
    boxes = read(geometry / 'validation_raw.json')
    sources = [read(score_dir / name / 'probabilities.json') for name in ('control', 'thermal')]
    samples, labels, confidence = [], [], []
    for key, objects in boxes.items():
        truth = gt[key]
        pairs = match([to_poly(o['points']) for o in truth], [to_poly(o['points']) for o in objects])
        matched = {j: truth[i]['label'] for i, j in pairs}
        samples.extend(zip(*(source[key] for source in sources), strict=True))
        labels.extend(matched.get(j, 'unmatched') for j in range(len(objects)))
        confidence.extend(o['score'] for o in objects)
    x = logits(np.asarray(samples))
    labels, confidence = np.asarray(labels), np.asarray(confidence)
    negatives = labels != 'hotspot'
    rate = 7 / negatives.sum()
    low, high = np.quantile(x[labels == 'solar_panel'], [1 - 10 * rate, 1 - rate], axis=0)
    scale = np.maximum(high - low, 1e-6)
    combined = ((x - high) / scale).mean(axis=1)
    eligible = confidence >= DETECTOR_FLOOR
    threshold = float(np.nextafter(np.sort(combined[eligible & negatives])[-8], np.inf))
    accepted = eligible & (combined >= threshold)
    counts = dict(Counter(labels[accepted]))
    if counts != (OLD_DEVELOPMENT_COUNTS if expected is None else expected):
        raise RuntimeError(f'Calibration did not reproduce the development result: {counts}')
    write(output, {'center': high.tolist(), 'scale': scale.tolist(), 'threshold': threshold,
                   'detector_floor': DETECTOR_FLOOR, 'development_counts': counts})


def infer(lab, inputs, out, ir_mode, classifiers=None, name=None, palette_offset=0.0):
    """classifiers: checkpoint paths whose anomaly probabilities are averaged (default IR_all.pt)."""
    import cv2
    import joblib
    import torch
    from infer import ModuleClassifier, run
    from thermal import ir_to_gray, module_features
    from ultralytics import YOLO

    if not torch.cuda.is_available():
        raise RuntimeError('An authorized GPU is required')
    out.mkdir(parents=True, exist_ok=False)
    ref = lab / 'runs/20261104_020509_group_sft/official_reference'
    official = lab / 'official/aicup_pv_baseline'
    baseline_path = ref / 'submission.json'
    if hashlib.sha256(baseline_path.read_bytes()).hexdigest() != BASELINE_SHA:
        raise RuntimeError('Baseline submission checksum mismatch')
    baseline = read(baseline_path)
    detections = read(ref / 'detections.json')
    if set(detections) != set(baseline):
        raise RuntimeError('Baseline geometry keys differ')
    ir_keys = sorted(key for key in baseline if key.startswith('test/IR/image/'))
    paths = {key: lab / 'project/data/9_30_test_set' / key for key in ir_keys}
    if not ir_keys or any(not path.is_file() for path in paths.values()):
        raise RuntimeError('Missing official IR test images')
    calibration = read(inputs / 'calibration.json')
    center, scale = np.asarray(calibration['center']), np.asarray(calibration['scale'])
    detector = YOLO(str(inputs / 'detector.pt'))
    recognition_size = int(ir_mode.split('-')[0])
    transfer = ir_mode.endswith('-to-960')
    raw = run(detector, paths.values(), 'IR', conf=0.05, anomaly_thr=0.05, imgsz=recognition_size)
    geometry = (run(detector, paths.values(), 'IR', conf=0.05, anomaly_thr=0.05, imgsz=960)
                if transfer else None)
    del detector
    torch.cuda.empty_cache()
    models = [ModuleClassifier(path, 'IR') for path in (classifiers or [inputs / 'IR_all.pt'])]
    thermal = joblib.load(inputs / 'thermal.joblib')
    diagnostics = {}
    for index, (key, path) in enumerate(paths.items()):
        objects = raw[path.stem]
        polygons = [obj['points'] for obj in objects]
        image = cv2.imread(str(path))
        if image is None:
            raise RuntimeError(f'Cannot read {path.name}')
        if polygons:
            neural = np.zeros(len(polygons))
            for model in models:
                # Frame-relative models need one reference over the whole frame, not per batch.
                reference = model.frame_reference(image, polygons) if model.frame_relative else None
                neural += np.concatenate([model(image, polygons[j:j+16], reference)[:, 1]
                                          for j in range(0, len(polygons), 16)])
            neural /= len(models)
            heat = thermal.predict_proba(module_features(ir_to_gray(image), polygons))[:, 1]
            scores = ((logits(np.column_stack((neural, heat))) - center) / scale).mean(axis=1)
        else:
            scores = []
        diagnostics[key] = [float(score) for score in scores]
        # Pseudo-colour frames: optional threshold shift (external palette site favoured a lower cut).
        palette = float(cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[..., 1].mean()) > 40
        threshold = calibration['threshold'] + (palette_offset if palette else 0.0)
        classified = [
            {'label': 'hotspot' if obj['score'] >= calibration['detector_floor']
             and score >= threshold else 'solar_panel', 'points': obj['points']}
            for obj, score in zip(objects, scores, strict=True)]
        if geometry is not None:
            classified = transfer_hotspots(geometry[path.stem], classified)
            classified = [{'label': obj['label'], 'points': obj['points']} for obj in classified]
        detections[key] = {'width': image.shape[1], 'height': image.shape[0], 'objects': classified}
        if index % 100 == 0:
            print(f'Scored {index}/{len(paths)} IR frames', flush=True)
    del models
    torch.cuda.empty_cache()
    write(out / 'detections.json', detections)
    write(out / 'fusion_scores.json', diagnostics)
    generated = out / 'qwen_predictions.json'
    subprocess.run([sys.executable, '-u', str(official / 'reason/infer_submission.py'),
                    '--dets', str(out / 'detections.json'), '--model', str(official / 'weights/qwen_reason'),
                    '--candidates', str(ref / 'sft_data/candidates.json'), '--mode', 'snap',
                    '--bs', '16', '--out', str(generated)], cwd=official, check=True)
    predictions = read(generated)
    if set(predictions) != set(baseline):
        raise RuntimeError('Qwen output keys differ from official baseline')
    submission = {key: predictions[key] if key in paths else baseline[key] for key in baseline}
    if any(not obj.get('reason', '').strip() for key in ir_keys for obj in submission[key]
           if obj['label'] == 'hotspot'):
        raise RuntimeError('Missing hotspot root-cause text')
    staged = out / 'candidate.pending.json'
    write(staged, submission)
    kit = lab / 'project/data/evaluation_kit/author-kit_1012'
    check = subprocess.run([sys.executable, str(kit / 'make_submission.py'), '--check', str(staged)],
                           cwd=kit, capture_output=True, text=True)
    (out / 'format_check.txt').write_text(check.stdout + check.stderr, encoding='utf-8')
    check.check_returncode()
    filename = name or OUTPUT_NAMES[ir_mode]
    candidate = staged.replace(out / filename)
    write(out / 'manifest.json', {
        'sha256': hashlib.sha256(candidate.read_bytes()).hexdigest(), 'frames': len(submission),
        'objects': dict(Counter(o['label'] for objects in submission.values() for o in objects)),
        'baseline_sha256': BASELINE_SHA, 'official_score': None, 'format_check_passed': True,
        'ir_mode': ir_mode, 'palette_offset': palette_offset,
        'classifiers': [str(path) for path in (classifiers or [inputs / 'IR_all.pt'])],
        'calibration': calibration, 'calibration_provenance': 'Frozen development scores before full-data refit',
    })


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest='mode', required=True)
    calibration = modes.add_parser('freeze')
    for key in ('geometry', 'scores', 'out'):
        calibration.add_argument(f'--{key}', type=Path, required=True)
    calibration.add_argument('--expect', type=json.loads,
                             help='JSON counts the frozen rule must reproduce (default: original fusion v1)')
    candidate = modes.add_parser('infer')
    for key in ('lab', 'inputs', 'out'):
        candidate.add_argument(f'--{key}', type=Path, required=True)
    candidate.add_argument('--ir-mode', choices=sorted(OUTPUT_NAMES), default='640')
    candidate.add_argument('--classifier', type=Path, action='append', help='repeat to average checkpoints')
    candidate.add_argument('--name', help='versioned output filename')
    candidate.add_argument('--palette-offset', type=float, default=0.0,
                           help='added to the fusion threshold on pseudo-colour frames (mean HSV saturation > 40)')
    args = parser.parse_args()
    if args.mode == 'freeze':
        freeze(args.geometry, args.scores, args.out, args.expect)
    else:
        infer(args.lab.resolve(), args.inputs.resolve(), args.out.resolve(), args.ir_mode,
              [path.resolve() for path in args.classifier] if args.classifier else None, args.name,
              args.palette_offset)
