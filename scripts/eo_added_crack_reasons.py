"""Replace the placeholder reason of cracks that were added after the official detector's set.

Cracks added by swap_eo_detector.py carry the base's most common crack reason. A crack is "added" when
its polygon does not occur in --official (the submission that still holds only official cracks). Only
added cracks change; polygons, labels, IR entries and the official cracks' reasons are untouched.
  qwen   the official Qwen snap reason, with the official reference IR detections as paired context
         (the context used for the official cracks)
  hedge  the training sentence with the highest minimum proxy score over the three crack categories
"""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

CRACK_CAUSES = ('C_struct', 'C_surface', 'C_impact')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--official', type=Path, required=True)
    parser.add_argument('--mode', choices=['qwen', 'hedge'], required=True)
    parser.add_argument('--matrix', type=Path, help='hedge: reason_matrix.json')
    parser.add_argument('--lab', type=Path, help='qwen: lab SolarDefect directory')
    parser.add_argument('--work', type=Path, help='qwen: new directory for intermediate files')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.mode == 'hedge' and args.matrix is None:
        parser.error('--mode hedge requires --matrix')
    if args.mode == 'qwen' and (args.lab is None or args.work is None):
        parser.error('--mode qwen requires --lab and --work')
    if args.out.exists():
        raise FileExistsError(args.out)
    base, official = read(args.base), read(args.official)
    if set(base) != set(official):
        raise ValueError('Submission keys differ')
    added = {}
    for key, objects in base.items():
        if '/EO/' in key:
            known = [o['points'] for o in official[key] if o['label'] == 'crack']
            indices = [i for i, o in enumerate(objects) if o['label'] == 'crack' and o['points'] not in known]
            if indices:
                added[key] = indices
    if args.mode == 'hedge':
        matrix = read(args.matrix)['matrix']
        sentence = max(sorted(matrix), key=lambda s: min(matrix[s][c] for c in CRACK_CAUSES))
        reasons = {(key, i): sentence for key, indices in added.items() for i in indices}
    else:
        args.lab, args.work = args.lab.resolve(), args.work.resolve()
        ref = args.lab / 'runs/20261104_020509_group_sft/official_reference'
        toolkit = args.lab / 'official/aicup_pv_baseline'
        reference = read(ref / 'detections.json')
        detections = {}
        for key in added:  # only frames with added cracks, plus their paired IR context
            pair = key.replace('/EO/', '/IR/')
            detections[key] = dict(reference[key], objects=[{'label': o['label'], 'points': o['points']}
                                                            for o in base[key]])
            detections[pair] = reference[pair]
        args.work.mkdir(parents=True, exist_ok=False)
        (args.work / 'detections.json').write_text(json.dumps(detections, ensure_ascii=False), encoding='utf-8')
        subprocess.run([sys.executable, '-u', 'reason/infer_submission.py', '--dets', str(args.work / 'detections.json'),
                        '--model', str(toolkit / 'weights/qwen_reason'),
                        '--candidates', str(ref / 'sft_data/candidates.json'), '--mode', 'snap', '--bs', '16',
                        '--out', str(args.work / 'qwen.json')], cwd=toolkit, check=True,
                       env={**os.environ, 'CUDA_VISIBLE_DEVICES': ''})
        generated = read(args.work / 'qwen.json')
        reasons = {}
        for key, indices in added.items():
            if [(o['label'], o['points']) for o in generated[key]] != [(o['label'], o['points']) for o in base[key]]:
                raise RuntimeError(f'Qwen output objects differ from the base in {key}')
            for i in indices:
                reasons[key, i] = generated[key][i]['reason']
    changed = 0
    for (key, i), reason in reasons.items():
        if not reason.strip():
            raise RuntimeError(f'Empty reason in {key}')
        changed += base[key][i]['reason'] != reason
        base[key][i]['reason'] = reason
    args.out.write_text(json.dumps(base, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    print({'added_cracks': len(reasons), 'reasons_changed': changed})
    for reason, n in Counter(reasons.values()).most_common():
        print(n, reason)
    print(hashlib.sha256(args.out.read_bytes()).hexdigest())


if __name__ == '__main__':
    main()
