"""Blend saved relabel scores of several self-training rounds by within-render rank (Codex round 12).

Each --scores file is the .scores.json written by test_track_pseudo.py relabel ({key: {index: prob}})
for the same polygons as --base. Per rendering (palette / gray), each round's scores are turned into
percentile ranks and averaged with --weights. The base's hotspot count per rendering is kept; the top
modules become hotspots, base hotspots winning ties. Hotspots keep their base reason; a promotion takes
the reason of the first --reason-source file in which that polygon is a hotspot, else the physics-rule
sentence. Polygons and EO are unchanged.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'src'))
sys.path.insert(0, str(HERE))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--scores', type=Path, nargs='+', required=True)
    parser.add_argument('--weights', type=float, nargs='+', required=True)
    parser.add_argument('--reason-source', type=Path, nargs='*', default=[])
    parser.add_argument('--reason-eo', type=Path, required=True)
    parser.add_argument('--matrix', type=Path, required=True)
    parser.add_argument('--test-root', type=Path, required=True)
    parser.add_argument('--thermal-model', type=Path, help='thermal logistic model (joblib) to add as a ranked score')
    parser.add_argument('--thermal-weight', type=float, default=0.0)
    parser.add_argument('--thermal-renders', nargs='+', default=['palette', 'gray'], choices=['palette', 'gray'])
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if len(args.scores) != len(args.weights) or args.out.exists():
        parser.error('one weight per scores file, and --out must not exist')
    from ir_promote import is_palette
    from rule_reason_candidate import best_sentences, cause
    from thermal import ir_to_gray, module_features
    base = json.loads(args.base.read_text(encoding='utf-8'))
    rounds = [json.loads(p.read_text()) for p in args.scores]
    sources = [json.loads(p.read_text(encoding='utf-8')) for p in args.reason_source]
    keys = sorted(set.intersection(*[set(r) for r in rounds]))
    kind = {k: 'palette' if is_palette(cv2.imread(str(args.test_root / k))) else 'gray' for k in keys}
    heat = {}
    if args.thermal_weight:
        import joblib
        thermal = joblib.load(args.thermal_model)
        for k in keys:
            idx = sorted(int(i) for i in rounds[0][k])
            p = thermal.predict_proba(module_features(ir_to_gray(cv2.imread(str(args.test_root / k))),
                                                      [base[k][i]['points'] for i in idx]))[:, 1]
            heat.update({(k, i): float(v) for i, v in zip(idx, p)})
    blended = {}
    for render in ('palette', 'gray'):
        nodes = [(k, int(i)) for k in keys if kind[k] == render for i in sorted(rounds[0][k], key=int)]
        total = np.zeros(len(nodes))
        for w, r in zip(args.weights, rounds):
            total += w * rankdata([r[k][str(i)] for k, i in nodes]) / len(nodes)
        weight = sum(args.weights)
        if args.thermal_weight and render in args.thermal_renders:
            # weights: classifier rounds keep their mix and get (1 - thermal_weight) of the total
            total = (1 - args.thermal_weight) * total / weight + args.thermal_weight * rankdata([heat[n] for n in nodes]) / len(nodes)
            weight = 1.0
        blended[render] = list(zip(total / weight, nodes))
    reason_eo = json.loads(args.reason_eo.read_text(encoding='utf-8'))
    sentences = best_sentences(json.loads(args.matrix.read_text(encoding='utf-8'))['matrix'])
    counts = Counter()
    for render, rows in blended.items():
        n = sum(base[k][i]['label'] == 'hotspot' for _, (k, i) in rows)
        order = sorted(rows, key=lambda t: (-t[0], base[t[1][0]][t[1][1]]['label'] != 'hotspot'))
        winners = {node for _, node in order[:n]}
        counts[f'{render}_hotspots'] = n
        for _, (k, i) in rows:
            o = base[k][i]
            if (k, i) in winners and o['label'] != 'hotspot':
                reason = next((s[k][i]['reason'] for s in sources if s[k][i]['label'] == 'hotspot'), None)
                if reason is None:
                    eo = any(x['label'] == 'crack' for x in reason_eo.get(k.replace('/IR/', '/EO/'), []))
                    f = module_features(ir_to_gray(cv2.imread(str(args.test_root / k))), [o['points']])[0]
                    reason = sentences[cause(f[2], f[3], f[4], eo)]
                    counts['rule_reason'] += 1
                base[k][i] = {'label': 'hotspot', 'points': o['points'], 'reason': reason}
                counts[f'{render}_promoted'] += 1
            elif (k, i) not in winners and o['label'] == 'hotspot':
                base[k][i] = {'label': 'solar_panel', 'points': o['points']}
                counts[f'{render}_demoted'] += 1
    with open(args.out, 'x', encoding='utf-8') as stream:
        stream.write(json.dumps(base, ensure_ascii=False, allow_nan=False))
    print(dict(counts), hashlib.sha256(args.out.read_bytes()).hexdigest())


if __name__ == '__main__':
    main()
