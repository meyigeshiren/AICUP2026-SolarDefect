"""Start one VLM experiment after the existing detector and model download finish."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def owned_process_alive(pid, expected):
    try:
        command = (Path('/proc') / str(pid) / 'cmdline').read_bytes()
    except FileNotFoundError:
        return False
    return expected.encode() in command


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--detector-run', type=Path, required=True)
    args = ap.parse_args()
    root = args.root.resolve()
    state = {'pid': os.getpid(), 'state': 'waiting_detector', 'official_score': None}
    def save():
        tmp = root / 'vlm_queue.tmp'
        tmp.write_text(json.dumps(state, indent=2))
        tmp.replace(root / 'vlm_queue.json')
    def cancelled():
        if (root / 'cancel_pending_vlm').exists():
            state.update(state='cancelled_before_training')
            save()
            return True
        return False
    save()
    try:
        while True:
            if cancelled():
                return
            detector = json.loads((args.detector_run / 'status.json').read_text())
            alive = owned_process_alive(detector['pid'], 'lab_detection_trial.py')
            state.update(detector_pid=detector['pid'], detector_alive=alive,
                         detector_modality=detector.get('modality'), detector_epoch=detector.get('epoch'))
            save()
            if not alive:
                if detector['state'] != 'complete':
                    raise RuntimeError('Detector ended without completing; inspect it before starting VLM')
                break
            time.sleep(15)
        state.update(state='waiting_model_download')
        save()
        while not (root / 'vlm_snapshot.json').is_file():
            if cancelled():
                return
            pid = int((root / 'fetch_vlm.pid').read_text())
            if not owned_process_alive(pid, 'fetch_vlm.py'):
                raise RuntimeError('Model downloader stopped without a snapshot; see fetch_vlm.log')
            time.sleep(15)
        probe = json.loads((root / 'runs/vlm_processor_probe_v1/processor_probe.json').read_text())
        assert probe['completion_matches_ground_truth'] and probe['probe_only']
        while True:
            if cancelled():
                return
            gpu = subprocess.run(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'],
                                 text=True, capture_output=True, check=True)
            active = [line.strip() for line in gpu.stdout.splitlines() if line.strip().isdigit()]
            if not active:
                break
            state.update(state='waiting_other_gpu_job', active_compute_pids=active)
            save()
            time.sleep(30)
        run = root / 'runs' / (datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S') + '_vlm_group')
        run.mkdir(parents=True, exist_ok=False)
        output = run / 'model'
        command = [sys.executable, '-u', str(root / 'project/src/train_vlm.py'),
            '--data', str(root / 'project/work/vlm_group_g01_v2'), '--out', str(output),
            '--cache', str(root / 'hf-cache'), '--official', str(root / 'official/aicup_pv_baseline'),
            '--epochs', '2', '--batch', '2', '--grad-accum', '4']
        state.update(state='starting_training', run=str(run), model_output=str(output), command=command)
        save()
        with (run / 'training.log').open('w') as log:
            child = subprocess.Popen(command, cwd=root / 'project', stdout=log, stderr=subprocess.STDOUT,
                env=dict(os.environ, TOKENIZERS_PARALLELISM='false', HF_HUB_DISABLE_TELEMETRY='1', CUDA_VISIBLE_DEVICES='0'))
            state.update(state='training', child_pid=child.pid)
            save()
            code = child.wait()
        if code:
            raise RuntimeError(f'VLM process exited {code}; inspect {run / "training.log"}')
        state.update(state='complete')
        save()
    except BaseException as error:
        state.update(state='failed', error=f'{type(error).__name__}: {error}')
        save()
        raise


if __name__ == '__main__':
    main()
