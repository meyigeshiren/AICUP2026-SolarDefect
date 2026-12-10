"""Run a group-separated text experiment and the unmodified official reference on lab GPU."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--epochs', type=float, default=4)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--val-groups', default='G01,G03,G09,G12')
    a = ap.parse_args()
    import torch
    assert torch.cuda.is_available(), 'CUDA is required; refusing CPU training'
    root = a.root.resolve()
    project = root / 'project'
    official = root / 'official/aicup_pv_baseline'
    run = root / 'runs' / (datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S') + '_group_sft')
    run.mkdir(parents=True, exist_ok=False)
    (root / 'latest_run.txt').write_text(str(run))
    env = dict(os.environ, PYTHONUNBUFFERED='1', PYTHONIOENCODING='utf-8',
               HF_HOME=str(root / 'hf-cache'), TOKENIZERS_PARALLELISM='false')
    status = {'pid': os.getpid(), 'run': str(run), 'official_score': None,
              'gpu': torch.cuda.get_device_name(0), 'torch': torch.__version__,
              'epochs': a.epochs, 'batch': a.batch, 'val_groups': a.val_groups,
              'leaderboard_upload': False, 'commands': []}
    def save():
        tmp = run / 'status.tmp'
        tmp.write_text(json.dumps(status, indent=2))
        tmp.replace(run / 'status.json')
    def step(name, args, cwd=project):
        command = [sys.executable, '-u', *map(str, args)]
        status.update(phase=name, state='running')
        status['commands'].append({'name': name, 'argv': command})
        save()
        print('START', name, str(run), flush=True)
        with (run / f'{name}.log').open('w') as log:
            proc = subprocess.Popen(command, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT)
            status['child_pid'] = proc.pid
            save()
            code = proc.wait()
        if code:
            status.update(state='failed', exit_code=code)
            save()
            raise RuntimeError(f'{name} failed: see {run / (name + ".log")}')
    save()
    train = project / 'data/9_16_train_set/train'
    test = project / 'data/9_30_test_set/test'
    sft = run / 'sft_data'
    step('prepare_group_sft', [project / 'src/build_group_sft.py',
         '--official', official, '--train-root', train,
         '--groups', project / 'data/supplement/SolarDefectDataset_supplement/train_groups.csv',
         '--val-groups', a.val_groups, '--out', sft])
    manifest = json.loads((sft / 'split_manifest.json').read_text())
    assert not set(manifest['train_groups']) & set(manifest['val_groups'])
    assert manifest['candidate_sentences_from_training_only']
    status['split'] = manifest
    save()
    step('train_group_sft', [official / 'reason/train_sft.py', '--data', sft,
         '--out', run / 'qwen_reason', '--epochs', a.epochs, '--bs', a.batch,
         '--revision', '7ae557604adf67be50417f59c2c2f167def9a775', '--precision', 'bf16'])
    assert (run / 'qwen_reason/final/config.json').is_file()
    step('validate_group_sft', [official / 'reason/eval_val.py', '--data', sft,
         '--model', run / 'qwen_reason/final', '--mode', 'snap', '--show-errors', '0'])
    # This uses the supplied all-training-data weights only as a public-test reference;
    # never treat their predictions on training frames as held-out evidence.
    reference = run / 'official_reference'
    step('official_reference', [official / 'pipeline.py', 'ir-norm', 'detect', 'dets',
         'sft-data', 'submit', '--train-root', train, '--test-root', test,
         '--reason-model', official / 'weights/qwen_reason', '--work', reference,
         '--device', '0'], cwd=official)
    kit = project / 'data/evaluation_kit/author-kit_1012'
    candidate = reference / 'submission.json'
    step('format_check', [kit / 'make_submission.py', '--check', candidate,
                          '--test-images', kit / 'test_images.csv'])
    data = json.loads(candidate.read_text())
    summary = {'reference_images': len(data),
               'reference_objects': dict(Counter(o['label'] for objects in data.values() for o in objects)),
               'reference_sha256': hashlib.sha256(candidate.read_bytes()).hexdigest(),
               'official_score': None, 'reference_status': 'format_checked_review_required',
               'trained_model': str(run / 'qwen_reason/final'),
               'note': 'Group text validation uses GT descriptors, not end-to-end official scoring.'}
    (run / 'summary.json').write_text(json.dumps(summary, indent=2))
    status.update(state='complete', phase='complete', summary=summary)
    save()
    print('EXPERIMENT_COMPLETE', run, flush=True)


if __name__ == '__main__':
    main()
