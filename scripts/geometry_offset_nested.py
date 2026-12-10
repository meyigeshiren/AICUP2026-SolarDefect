"""Nested leave-one-site-out search of the IR polygon expansion distance (CPU only, no training).

Geometry: diagnostic-1 fold detector polygons (`ir_folds_base_20261124/base_<g>/validation_raw.json`,
G01-G04 each held out). To isolate geometry, each polygon takes the class of the GT module it matches
(IoU >= 0.5 on the unexpanded polygon); unmatched polygons are solar_panel. Every polygon is expanded by
the class's distance with `expand_ir_polygons.expand` (mitred, clipped to the frame; polygons it cannot
expand stay unchanged), as v44/v70 did with 0.5 px. For each held-out fold the distance with the best
mean F1 on the other three folds is chosen (ties: the smaller distance) and evaluated on the fold.
Pre-registered in docs/experiments/2026-12-01-geometry.md.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from diag_common import frame_id, load_groups, load_train_gt, per_group_stats  # noqa: E402
from evaluate import match, to_poly  # noqa: E402
from expand_ir_polygons import expand  # noqa: E402

SITES = ['G01', 'G02', 'G03', 'G04']
GRID = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5]
CURRENT = 0.5


def oracle_labels(raw, gt):
    """One-to-one IoU >= 0.5 matching (evaluate.match) on the unexpanded polygons; matched polygons take
    the GT class, all others are solar_panel. Fixing labels at d = 0 slightly favours small distances for
    hotspots (a near-threshold hotspot cannot be recovered by expanding); stated in the report."""
    out = {}
    for key, objects in raw.items():
        pairs = dict((j, i) for i, j in match([to_poly(o['points']) for o in gt[key]],
                                              [to_poly(o['points']) for o in objects]))
        out[key] = [(gt[key][pairs[j]]['label'] if j in pairs else 'solar_panel', o['points'])
                    for j, o in enumerate(objects)]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--runs', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    groups, gt = load_groups(), load_train_gt('IR')
    f1 = {c: {g: {} for g in SITES} for c in ('solar_panel', 'hotspot')}
    for g in SITES:
        raw = json.loads((a.runs / f'ir_folds_base_20261124/base_{g}/validation_raw.json').read_text(encoding='utf-8'))
        expect = {k for k in gt if groups[frame_id(k)] == g}
        assert set(raw) == expect, g
        lab = oracle_labels(raw, gt)
        sub_gt = {k: gt[k] for k in raw}
        for d in GRID:
            # expand() also clips to the frame and rounds, so it is applied uniformly, including d = 0
            pred = {k: [{'label': l, 'points': (expand(p, d) or p)} for l, p in v] for k, v in lab.items()}
            st = per_group_stats(sub_gt, pred, groups, ['solar_panel', 'hotspot'])
            for c in f1:
                f1[c][g][d] = st[c][g]['F1_TIoU']
    res, md = {}, []
    for c in f1:
        rows = []
        for g in SITES:
            others = [s for s in SITES if s != g]
            # tie (to 1e-12) -> smaller distance
            best = max(GRID, key=lambda d: (round(float(np.mean([f1[c][s][d] for s in others])), 12), -d))
            rows.append({'site': g, 'chosen': best, 'nested': f1[c][g][best], 'current': f1[c][g][CURRENT],
                         'grid': f1[c][g]})
        diff = [r['nested'] - r['current'] for r in rows]
        res[c] = {'folds': rows, 'mean_nested': float(np.mean([r['nested'] for r in rows])),
                  'std_nested': float(np.std([r['nested'] for r in rows], ddof=1)),
                  'mean_current': float(np.mean([r['current'] for r in rows])),
                  'std_current': float(np.std([r['current'] for r in rows], ddof=1)),
                  'mean_gain': float(np.mean(diff)), 'std_gain': float(np.std(diff, ddof=1)), 'folds_improved': int(sum(x > 0 for x in diff)),
                  'worst_fold_change': float(min(diff))}
        res[c]['passes'] = bool(res[c]['mean_gain'] >= 0.005 and res[c]['folds_improved'] >= 3
                                and res[c]['worst_fold_change'] >= -0.005)
        md += [f'**{c}**：巢狀 {res[c]["mean_nested"]:.4f} ± {res[c]["std_nested"]:.4f}，現行 0.5 px '
               f'{res[c]["mean_current"]:.4f} ± {res[c]["std_current"]:.4f}，平均增益 {res[c]["mean_gain"]:+.4f}，'
               f'（std {res[c]["std_gain"]:.4f}），進步 fold {res[c]["folds_improved"]}/4，最差 fold {res[c]["worst_fold_change"]:+.4f}，'
               f'達標：{res[c]["passes"]}', '',
               '| 留出 | 選到的 d | 巢狀 F1 | 0.5 px F1 | ' + ' | '.join(f'd={d}' for d in GRID) + ' |',
               '|' + ' --- |' * (4 + len(GRID))]
        for r in rows:
            md.append(f"| {r['site']} | {r['chosen']} | {r['nested']:.4f} | {r['current']:.4f} | " +
                      ' | '.join(f"{r['grid'][d]:.4f}" for d in GRID) + ' |')
        md.append('')
    (a.out / 'offset_nested.json').write_text(json.dumps(res, indent=1), encoding='utf-8')
    (a.out / 'offset_nested.md').write_text('\n'.join(md), encoding='utf-8')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
