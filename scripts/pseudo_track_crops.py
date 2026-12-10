"""Held-out simulation of multi-view pseudo-labels for the IR hotspot classifier (Codex round 9, idea 3).

For one held-out group g, out-of-fold scores of the existing ConvNeXt (3 seeds) and dense detector
scores on the GT modules are standardised and averaged as in ir_fused_candidate.py. The decision
threshold is the F1-optimal cut on the OTHER three groups, so no label of g is used. GT modules of g
are joined into multi-view components with the training IR homographies (multiview_pairs.py). Every
view of a component whose decisions are unanimous (all hotspot or all normal, >= 2 views) gets that
decision as a pseudo-label. The output CSV (path, cls) lists those crops for train_cls.py
--extra-index; a JSON summary reports pseudo-label precision against GT for the record only.
"""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from evaluate import match, to_poly  # noqa: E402

GROUPS = ('G01', 'G02', 'G03', 'G04')


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def load(classifier_dir, dense_dir, g):
    zs = [np.load(classifier_dir / g / f'seed{s}' / 'IR_val_latest.npz') for s in range(3)]
    rows = json.loads((dense_dir / f'base_{g}.json').read_text())['rows']
    frames, y = zs[0]['frames'], zs[0]['labels'] > 0
    if [r['frame'] for r in rows] != list(frames):
        raise ValueError(f'Dense and classifier rows differ in {g}')
    cls = logit(np.mean([1 - z['probabilities'][:, 0] for z in zs], axis=0))
    return frames, y, cls, logit([r['score'] for r in rows])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--group', choices=GROUPS, required=True)
    parser.add_argument('--fold-classifier', type=Path, required=True)
    parser.add_argument('--fold-dense', type=Path, required=True)
    parser.add_argument('--pairs', type=Path, required=True)
    parser.add_argument('--labels', type=Path, required=True, help='training IR label directory')
    parser.add_argument('--crops', type=Path, required=True, help='work/crops/IR')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    data = {g: load(args.fold_classifier, args.fold_dense, g) for g in GROUPS}
    others = [g for g in GROUPS if g != args.group]
    stats = []
    for k in (2, 3):
        pool = np.concatenate([data[g][k][~data[g][1]] for g in others])
        q1, q3 = np.percentile(pool, [25, 75])
        stats.append((np.median(pool), max(q3 - q1, 1e-6)))

    def fused(g):
        return ((data[g][2] - stats[0][0]) / stats[0][1] + (data[g][3] - stats[1][0]) / stats[1][1]) / 2

    y_other = np.concatenate([data[g][1] for g in others])
    z_other = np.concatenate([fused(g) for g in others])
    best = max(np.quantile(z_other, np.linspace(0.9, 0.9995, 400)),
               key=lambda t: 2 * (y_other & (z_other >= t)).sum() / max(2 * (y_other & (z_other >= t)).sum()
                                                                        + (~y_other & (z_other >= t)).sum()
                                                                        + (y_other & (z_other < t)).sum(), 1))
    frames, y, _, _ = data[args.group]
    decision = fused(args.group) >= best
    index, count = {}, defaultdict(int)
    for row, f in enumerate(frames):
        index[(str(f), count[str(f)])] = row
        count[str(f)] += 1
    parent = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    inside = to_poly([[-5, -5], [645, -5], [645, 517], [-5, 517]])
    shapes = lambda f: json.loads((args.labels / f'{f}.json').read_text(encoding='utf-8'))['shapes']
    for p in json.loads(args.pairs.read_text()):
        a, b = p['a'][:-4], p['b'][:-4]
        if not p['H'] or (a, 0) not in index or (b, 0) not in index:
            continue
        sa, sb, H = shapes(a), shapes(b), np.array(p['H'])
        mapped = [to_poly(cv2.perspectiveTransform(np.float32(o['points']).reshape(-1, 1, 2), H).reshape(-1, 2).tolist())
                  for o in sa]
        keep = [i for i, q in enumerate(mapped) if q is not None and q.within(inside)]
        for x, j in match([mapped[i] for i in keep], [to_poly(o['points']) for o in sb]):
            parent[find((a, keep[x]))] = find((b, j))
    comps = defaultdict(list)
    for node in list(parent):
        comps[find(node)].append(node)
    out, summary = [], defaultdict(int)
    for comp in comps.values():
        rows = [index[n] for n in comp]
        votes = decision[rows]
        if len(rows) < 2 or len({f for f, _ in comp}) != len(comp) or votes.any() != votes.all():  # one view per frame
            continue
        label = int(votes[0])
        for (f, j), r in zip(comp, rows):
            out.append({'path': str(args.crops / f'{f}_{j:03d}.jpg'), 'cls': label})
            summary[f'pseudo_{label}'] += 1
            summary[f'pseudo_{label}_correct'] += int(y[r] == bool(label))
    missing = [o['path'] for o in out if not Path(o['path']).exists()]
    if missing:
        raise FileNotFoundError(missing[:3])
    with open(args.out, 'w', newline='') as stream:
        w = csv.DictWriter(stream, fieldnames=['path', 'cls'])
        w.writeheader()
        w.writerows(out)
    summary.update(threshold=float(best), modules=int(len(y)), hotspots=int(y.sum()))
    args.out.with_suffix('.json').write_text(json.dumps(summary, indent=2))
    print(args.group, dict(summary))


if __name__ == '__main__':
    main()
