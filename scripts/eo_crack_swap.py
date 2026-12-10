"""Re-rank EO crack candidates with a module crack verifier at a fixed crack count (Codex round 11).

Pool: the base's cracks (incumbents) plus crack polygons from --candidates files that overlap no
incumbent (IoU < 0.5), de-duplicated. Each pool polygon is warped to a module crop and scored with the
mean anomaly probability of the --classifier checkpoints (EO, binary). The top-N pool members become the
cracks, N = number of incumbents (times --count-scale); incumbents win ties. A demoted incumbent becomes
solar_panel without a reason. A promoted candidate relabels the base panel it overlaps most (IoU >= 0.5)
or, without one, is appended; promotions get --reason. IR and every other object are unchanged.

Held-out verifier AP (ConvNeXt-Tiny, seed 0): G04 0.950, G07 1.000, G01 0.012 (G01's surface cracks are
not recognised), so this is a probe.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'src'))
sys.path.insert(0, str(HERE))
from eo_multiview_crack_rescue import corners, iou  # noqa: E402
from evaluate import to_poly  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--candidates', type=Path, nargs='+', required=True)
    parser.add_argument('--classifier', type=Path, action='append', required=True)
    parser.add_argument('--test-root', type=Path, required=True)
    parser.add_argument('--reason', required=True)
    parser.add_argument('--count-scale', type=float, default=1.0)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    from infer import ModuleClassifier
    models = [ModuleClassifier(p, 'EO') for p in args.classifier]
    base = json.loads(args.base.read_text(encoding='utf-8'))
    pool = []  # (key, polygon points, incumbent index or None)
    for key, objects in base.items():
        if '/EO/' in key:
            pool += [(key, corners(o['points']), i) for i, o in enumerate(objects) if o['label'] == 'crack']
    for path in args.candidates:
        for key, objects in json.loads(path.read_text(encoding='utf-8')).items():
            if '/EO/' not in key:
                continue
            for o in objects:
                p = to_poly(corners(o['points'])) if o['label'] == 'crack' else None
                if p is not None and all(iou(p, to_poly(q)) < 0.5 for k, q, _ in pool if k == key):
                    pool.append((key, corners(o['points']), None))
    scores = []
    for key in sorted({k for k, _, _ in pool}):
        image = cv2.imread(str(args.test_root / key))
        if image is None:
            raise RuntimeError(f'Cannot read {key}')
        members = [m for m in pool if m[0] == key]
        prob = np.mean([m(image, [q for _, q, _ in members])[:, 1:].sum(1) for m in models], axis=0)
        scores += [(float(s), member) for s, member in zip(prob, members)]
    incumbents = sum(m[2] is not None for _, m in scores)
    n = round(incumbents * args.count_scale)
    order = sorted(scores, key=lambda t: (-t[0], t[1][2] is None))
    winners = {id(m) for _, m in order[:n]}
    counts = Counter(pool=len(pool), incumbents=incumbents)
    for s, member in scores:
        key, points, index = member
        keep = id(member) in winners
        if index is not None and not keep:
            base[key][index] = {'label': 'solar_panel', 'points': base[key][index]['points']}
            counts['demoted'] += 1
        elif index is None and keep:
            c = to_poly(points)
            panels = [(iou(c, to_poly(corners(o['points']))), i) for i, o in enumerate(base[key])
                      if o['label'] == 'solar_panel' and to_poly(corners(o['points'])) is not None]
            best = max(panels, default=(0, None))
            if best[0] >= 0.5:
                base[key][best[1]] = {'label': 'crack', 'points': base[key][best[1]]['points'], 'reason': args.reason}
                counts['promoted_relabel'] += 1
            else:
                base[key].append({'label': 'crack', 'points': [[float(x), float(y)] for x, y in points], 'reason': args.reason})
                counts['promoted_append'] += 1
    with open(args.out, 'x', encoding='utf-8') as stream:
        stream.write(json.dumps(base, ensure_ascii=False, allow_nan=False))
    args.out.with_suffix('.scores.json').write_text(json.dumps([[s, k, i] for s, (k, _, i) in scores]))
    print(dict(counts), hashlib.sha256(args.out.read_bytes()).hexdigest())


if __name__ == '__main__':
    main()
