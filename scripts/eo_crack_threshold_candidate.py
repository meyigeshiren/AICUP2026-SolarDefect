"""Rebuild EO detections from the official detector's raw output at a lower crack threshold.

IR objects and reasons are copied unchanged from a base submission. Only EO entries are regenerated.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import sys


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False), encoding='utf-8')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def detections(official, ref, test_root, crack, out):
    subprocess.run([sys.executable, 'reason/yolo2dets.py', '--test-root', str(test_root),
                    '--eo-labels', str(ref / 'detect/test_EO/labels'),
                    '--ir-labels', str(ref / 'detect/test_IR/labels'),
                    '--names', 'crack,hotspot,solar_panel',
                    '--conf', f'solar_panel=0.25,hotspot=0.25,crack={crack}', '--out', str(out)],
                   cwd=official, check=True)
    return read(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lab', type=Path, required=True)
    parser.add_argument('--base-submission', type=Path, required=True)
    parser.add_argument('--crack', type=float, required=True)
    parser.add_argument('--name', required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    lab, out = args.lab.resolve(), args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    ref = lab / 'runs/20261104_020509_group_sft/official_reference'
    official = lab / 'official/aicup_pv_baseline'
    test_root = lab / 'project/data/9_30_test_set/test'

    # The default threshold must reproduce the official EO detections exactly.
    check = detections(official, ref, test_root, 0.25, out / 'detections_check_025.json')
    reference = read(ref / 'detections.json')
    eo_keys = sorted(k for k in reference if '/EO/' in k)
    if not eo_keys or any(check[k] != reference[k] for k in eo_keys):
        raise RuntimeError('Default threshold does not reproduce the official EO detections')

    lowered = detections(official, ref, test_root, args.crack, out / 'detections_eo_lowered.json')
    # Qwen prompts include the paired IR objects. The official reference IR detections reproduce
    # the base EO reasons, so only the EO objects change between the two runs.
    merged = read(ref / 'detections.json')
    if set(merged) != set(lowered):
        raise RuntimeError('Detection keys differ')
    for key in eo_keys:
        merged[key] = lowered[key]
    write(out / 'detections.json', merged)

    generated = out / 'qwen_predictions.json'
    subprocess.run([sys.executable, '-u', 'reason/infer_submission.py', '--dets', str(out / 'detections.json'),
                    '--model', str(official / 'weights/qwen_reason'),
                    '--candidates', str(ref / 'sft_data/candidates.json'), '--mode', 'snap',
                    '--bs', '16', '--out', str(generated)], cwd=official, check=True)
    predictions = read(generated)
    base = read(args.base_submission)
    if set(predictions) != set(base):
        raise RuntimeError('Qwen output keys differ from base submission')
    submission = {key: predictions[key] if key in eo_keys else base[key] for key in base}
    # A new crack in a frame changes the prompt's object counts. Keep base reasons for unchanged
    # cracks so the probe isolates the added detections.
    for key in eo_keys:
        reasons = {json.dumps(o['points']): o['reason'] for o in base[key] if o['label'] == 'crack'}
        for obj in submission[key]:
            if obj['label'] == 'crack' and json.dumps(obj['points']) in reasons:
                obj['reason'] = reasons[json.dumps(obj['points'])]
    if any(not obj.get('reason', '').strip() for key in eo_keys for obj in submission[key]
           if obj['label'] == 'crack'):
        raise RuntimeError('Missing crack root-cause text')
    for key in eo_keys:
        base_cracks = [o for o in base[key] if o['label'] == 'crack']
        new_cracks = [o for o in submission[key] if o['label'] == 'crack']
        if args.crack <= 0.25 and any(o not in new_cracks for o in base_cracks):
            raise RuntimeError(f'Base crack or its reason changed in {key}')
        if args.crack >= 0.25 and any(o not in base_cracks for o in new_cracks):
            raise RuntimeError(f'Unexpected crack or reason in {key}')
    staged = out / 'candidate.pending.json'
    write(staged, submission)
    kit = lab / 'project/data/evaluation_kit/author-kit_1012'
    result = subprocess.run([sys.executable, str(kit / 'make_submission.py'), '--check', str(staged)],
                            cwd=kit, capture_output=True, text=True)
    (out / 'format_check.txt').write_text(result.stdout + result.stderr, encoding='utf-8')
    result.check_returncode()
    candidate = staged.replace(out / args.name)
    write(out / 'manifest.json', {
        'sha256': sha(candidate), 'frames': len(submission),
        'objects': dict(Counter(o['label'] for objects in submission.values() for o in objects)),
        'base_submission_sha256': sha(args.base_submission), 'crack_threshold': args.crack,
        'official_score': None, 'format_check_passed': True,
    })


if __name__ == '__main__':
    main()
