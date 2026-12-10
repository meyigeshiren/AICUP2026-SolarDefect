"""Leakage-free, stricter multi-view pseudo-labels for one held-out IR group (Codex round 10, step 1).

Teacher for outer group g: the three existing fold ConvNeXt seeds trained without g (out-of-fold
anomaly probability on g's GT modules; classifier only). Calibration uses only inner-fold scores: models
trained without g AND h, scored on h, for every source group h != g (runs/.../inner/g_h). No label of g
and no model that saw g is used to choose thresholds.

Cutoffs on the pooled inner calibration scores (mean of the teacher seeds is approximated by the single
inner seed):
  t_pos     smallest score whose precision on the calibration pool is >= --pos-precision
  t_neg     score below which only --neg-miss of calibration hotspots fall
  t_single  smallest score whose calibration precision is >= --single-precision
A multi-view component (>= 2 distinct frames, one view per frame) becomes positive when at least 2/3 of
its views have teacher score >= t_pos, at least two distinct frames qualify, no view is below t_neg, and
at least two of the three seeds put every qualifying view above t_pos. It becomes negative when every
view is below t_neg. With --singletons, modules outside components become positive when all three seeds
exceed t_single and negative when all three are below t_neg (negatives capped by --max-single-neg).
Writes a train_cls.py --extra-index CSV and a JSON summary (pseudo-label precision is for the record only).
"""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import random
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from evaluate import match, to_poly  # noqa: E402

GROUPS = ('G01', 'G02', 'G03', 'G04')


def anomaly(z):
    return 1 - z['probabilities'][:, 0]


def precision_cut(scores, labels, precision):
    order = np.argsort(-scores)
    tp = np.cumsum(labels[order])
    prec = tp / np.arange(1, len(order) + 1)
    ok = np.where(prec >= precision)[0]
    return float(scores[order][ok.max()]) if len(ok) else float('inf')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--group', choices=GROUPS, required=True)
    parser.add_argument('--fold-classifier', type=Path, required=True)
    parser.add_argument('--inner', type=Path, required=True)
    parser.add_argument('--pairs', type=Path, required=True)
    parser.add_argument('--labels', type=Path, required=True)
    parser.add_argument('--crops', type=Path, required=True)
    parser.add_argument('--pos-precision', type=float, default=0.95)
    parser.add_argument('--single-precision', type=float, default=0.995)
    parser.add_argument('--neg-miss', type=float, default=0.02)
    parser.add_argument('--singletons', action='store_true')
    parser.add_argument('--max-single-neg', type=int, default=3000)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    g = args.group
    cal_s, cal_y = [], []
    for h in GROUPS:
        if h == g:
            continue
        z = np.load(args.inner / f'{g}_{h}' / 'IR_val_latest.npz')
        keep = z['groups'] == h
        cal_s.append(anomaly(z)[keep])
        cal_y.append(z['labels'][keep] > 0)
    cal_s, cal_y = np.concatenate(cal_s), np.concatenate(cal_y)
    t_pos = precision_cut(cal_s, cal_y, args.pos_precision)
    t_single = precision_cut(cal_s, cal_y, args.single_precision)
    t_neg = float(np.quantile(cal_s[cal_y], args.neg_miss))
    seeds = [np.load(args.fold_classifier / g / f'seed{s}' / 'IR_val_latest.npz') for s in range(3)]
    frames, y = seeds[0]['frames'], seeds[0]['labels'] > 0
    per_seed = np.stack([anomaly(z) for z in seeds])
    teacher = per_seed.mean(0)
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
    out, summary, in_comp = [], defaultdict(int), set()
    for comp in comps.values():
        if len({f for f, _ in comp}) != len(comp) or len(comp) < 2:
            continue
        rows = [index[n] for n in comp]
        in_comp.update(rows)
        s = teacher[rows]
        qualify = (s >= t_pos) & ((per_seed[:, rows] >= t_pos).sum(0) >= 2)
        label = None
        if qualify.sum() >= 2 and qualify.mean() >= 2 / 3 and (s >= t_neg).all():
            label = 1
        elif (s < t_neg).all():
            label = 0
        if label is None:
            continue
        for (f, j), r in zip(comp, rows):
            out.append({'path': str(args.crops / f'{f}_{j:03d}.jpg'), 'cls': label})
            summary[f'track_{label}'] += 1
            summary[f'track_{label}_correct'] += int(y[r] == bool(label))
    if args.singletons:
        single = [r for r in range(len(y)) if r not in in_comp]
        name = {r: f'{f}_{j:03d}.jpg' for (f, j), r in index.items()}
        pos = [r for r in single if (per_seed[:, r] >= t_single).all()]
        neg = [r for r in single if (per_seed[:, r] < t_neg).all()]
        random.Random(0).shuffle(neg)
        for label, rows in ((1, pos), (0, neg[:args.max_single_neg])):
            for r in rows:
                out.append({'path': str(args.crops / name[r]), 'cls': label})
                summary[f'single_{label}'] += 1
                summary[f'single_{label}_correct'] += int(y[r] == bool(label))
    missing = [o['path'] for o in out if not Path(o['path']).exists()]
    if missing:
        raise FileNotFoundError(missing[:3])
    with open(args.out, 'w', newline='') as stream:
        w = csv.DictWriter(stream, fieldnames=['path', 'cls'])
        w.writeheader()
        w.writerows(out)
    summary.update(t_pos=t_pos, t_neg=t_neg, t_single=t_single, modules=int(len(y)), hotspots=int(y.sum()))
    args.out.with_suffix('.json').write_text(json.dumps(summary, indent=2))
    print(g, dict(summary))


if __name__ == '__main__':
    main()
