"""Held-out comparison: ConvNeXt module scores, detector dense scores, and their combination.

Both score sets are on the same ground-truth modules of each held-out hotspot group (G01-G04):
ConvNeXt-Tiny absolute three-seed mean, last epoch (runs/ir_cls_relative_20261115b), and
ir_dense_scores.py output for a detector arm. Rows are aligned by frame and annotation order and
checked against the labels. Combination: mean of logits standardised with each source's own
normal-module median and interquartile range estimated on the OTHER held-out groups' modules, so no
held-out label enters its own transform. Reports AP and hotspots found at 5 false calls per 1,000
normal modules (threshold from the held-out normals: a ranking diagnostic, not an operating point).
"""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

GROUPS = ('G01', 'G02', 'G03', 'G04')


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def found_at(y, s, rate=5):
    normal = np.sort(s[~y])[::-1]
    allowed = int(rate * len(normal) / 1000)
    threshold = normal[allowed] if allowed < len(normal) else -np.inf
    return int((y & (s > threshold)).sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--classifier', type=Path, required=True, help='ir_cls_relative_20261115b/convnext_tiny_absolute')
    parser.add_argument('--dense', type=Path, required=True, help='dense_20261125 directory')
    parser.add_argument('--arms', default='base,std,mean,excess,sham')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    data = {}
    for g in GROUPS:
        seeds = [np.load(args.classifier / g / f'seed{s}' / 'IR_val_latest.npz') for s in range(3)]
        if any((z['frames'] != seeds[0]['frames']).any() or (z['labels'] != seeds[0]['labels']).any() for z in seeds):
            raise ValueError(f'Seed rows differ in {g}')
        data[g] = {'frames': seeds[0]['frames'], 'y': seeds[0]['labels'] > 0,
                   'cls': logit(np.mean([1 - z['probabilities'][:, 0] for z in seeds], axis=0))}
    report, pooled = {}, {}
    for arm in args.arms.split(','):
        dense = {}
        for g in GROUPS:
            path = args.dense / f'{arm}_{g}.json'
            if not path.exists():
                break
            rows = json.loads(path.read_text())['rows']
            if [r['frame'] for r in rows] != list(data[g]['frames']) or \
                    np.any(np.array([r['hotspot'] for r in rows]) != data[g]['y']):
                raise ValueError(f'Row order or labels differ for {arm} {g}')
            dense[g] = logit([r['score'] for r in rows])
        if len(dense) < len(GROUPS):
            continue
        report[arm] = {}
        for g in GROUPS:
            others = [h for h in GROUPS if h != g]
            y = data[g]['y']
            parts = []
            for source in ('cls', 'dense'):
                pool = np.concatenate([(data[h]['cls'] if source == 'cls' else dense[h])[~data[h]['y']] for h in others])
                median, q1, q3 = np.median(pool), *np.percentile(pool, [25, 75])
                value = data[g]['cls'] if source == 'cls' else dense[g]
                parts.append((value - median) / max(q3 - q1, 1e-6))
            fused, maximum = np.mean(parts, axis=0), np.max(parts, axis=0)
            pooled.setdefault(arm, []).append((y, fused, maximum))
            report[arm][g] = {name: {'ap': float(average_precision_score(y, s)), 'found_at_5': found_at(y, s)}
                              for name, s in (('classifier', data[g]['cls']), ('dense', dense[g]), ('fused', fused),
                                                                            ('max', maximum))}
            report[arm][g]['hotspots'] = int(y.sum())
    # One shared threshold per combination across the four held-out groups (standardised scales).
    for arm, items in pooled.items():
        y = np.concatenate([i[0] for i in items])
        for k, name in ((1, 'fused'), (2, 'max')):
            s = np.concatenate([i[k] for i in items])
            best = None
            for t in np.quantile(s, np.linspace(0.90, 0.9995, 400)):
                tp, fp = int((y & (s >= t)).sum()), int((~y & (s >= t)).sum())
                f1 = 2 * tp / max(2 * tp + fp + int((y & (s < t)).sum()), 1)
                if best is None or f1 > best[0]:
                    best = (f1, float(t), tp, fp)
            report[arm][f'pooled_{name}'] = {'f1': best[0], 'threshold': best[1], 'tp': best[2], 'fp': best[3],
                                              'hotspots': int(y.sum())}
            print(arm, 'pooled', name, report[arm][f'pooled_{name}'])
    args.out.write_text(json.dumps(report, indent=2))
    for arm, groups in report.items():
        for g, r in groups.items():
            if g.startswith('G'):
                print(arm, g, r['hotspots'], {k: (round(v['ap'], 3), v['found_at_5']) for k, v in r.items() if k != 'hotspots'})


if __name__ == '__main__':
    main()
