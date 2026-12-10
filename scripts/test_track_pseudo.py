"""Transductive multi-view pseudo-labels for the IR hotspot classifier (test-set version).

Step 'crops': join the base submission's IR polygons into multi-view components (multiview_vote.py), skip
components that contain two polygons of the same frame, and
write the rectified crop of every view of a unanimous component (all hotspot or all panel, >= 2 views)
with that label as pseudo-label, as a train_cls.py --extra-index CSV.

Step 'relabel': score every valid IR polygon of the base with the given classifier checkpoints (mean
anomaly probability, flip TTA) and keep the base's hotspot count separately on pseudo-colour and gray
frames: the top-N modules of each kind become hotspots (base hotspots win ties). Kept hotspots keep their
reasons, promotions get the physics-rule sentence with v22's EO crack flag, demotions lose their reason.
Polygons and EO are unchanged.

Held-out simulation (pseudo_track_crops.py, runs/pseudo_tracks_20261128): with correct pseudo-labels the
held-out AP rose 0.595 -> 0.970 (G03) and 0.990 -> 0.999 (G02); with mostly wrong positives (G01, 5 of
36 correct) it collapsed 0.880 -> 0.094.
"""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'src'))
sys.path.insert(0, str(HERE))


def crops(args):
    from crops import warp_module
    from multiview_vote import components
    base = json.loads(args.base.read_text(encoding='utf-8'))
    comps = components(base, json.loads(args.pairs.read_text()))
    args.out_dir.mkdir(parents=True, exist_ok=False)
    rows, counts, images = [], Counter(), {}
    for c in comps:
        if len({k for k, _ in c}) != len(c):  # two polygons of one frame cannot be the same module
            counts['skipped_repeated_frame'] += 1
            continue
        labels = {base[k][i]['label'] == 'hotspot' for k, i in c}
        if len(labels) != 1:
            continue
        hot = int(labels.pop())
        for k, i in c:
            if k not in images:
                images[k] = cv2.imread(str(args.test_root / k))
            path = args.out_dir / f'{Path(k).stem}_{i:03d}.jpg'
            cv2.imwrite(str(path), warp_module(images[k], base[k][i]['points'], 'IR'))
            rows.append({'path': str(path), 'cls': hot})
            counts[f'pseudo_{hot}'] += 1
    with open(args.out_dir / 'index.csv', 'w', newline='') as stream:
        w = csv.DictWriter(stream, fieldnames=['path', 'cls'])
        w.writeheader()
        w.writerows(rows)
    print(dict(counts), 'components', len(comps))


def relabel(args):
    from infer import ModuleClassifier
    from ir_promote import is_palette
    from rule_reason_candidate import best_sentences, cause
    from thermal import ir_to_gray, module_features
    if args.out.exists():
        raise FileExistsError(args.out)
    base = json.loads(args.base.read_text(encoding='utf-8'))
    reason_eo = json.loads(args.reason_eo.read_text(encoding='utf-8'))
    sentences = best_sentences(json.loads(args.matrix.read_text(encoding='utf-8'))['matrix'])
    models = [ModuleClassifier(p, 'IR') for p in args.classifier]
    if any(m.frame_relative for m in models):
        raise ValueError('Classifiers must be absolute')
    entries = {'palette': [], 'gray': []}
    images = {}
    for key in sorted(k for k in base if '/IR/' in k):
        objects = base[key]
        valid = [i for i, o in enumerate(objects) if len(o['points']) > 2
                 and cv2.contourArea(np.float32(o['points'])) > 1]
        if not valid:
            continue
        image = cv2.imread(str(args.test_root / key))
        if image is None:
            raise RuntimeError(f'Cannot read {key}')
        images[key] = image
        polys = [objects[i]['points'] for i in valid]
        p = np.mean([np.concatenate([m(image, polys[j:j + 32])[:, 1:].sum(1) for j in range(0, len(polys), 32)])
                     for m in models], axis=0)
        kind = 'palette' if is_palette(image) else 'gray'
        entries[kind] += [(float(s), objects[i]['label'] == 'hotspot', key, i) for s, i in zip(p, valid)]
    if args.view_mix:
        # Soft cross-view reranking (Codex round 11): within-render percentile mixed with the median
        # percentile of the module's other registered views (held-out fixed-count F1 G02 0.926 -> 0.942,
        # G03 0.839 -> 0.903, G01/G04 unchanged).
        from scipy.stats import rankdata
        from multiview_vote import components
        percentile = {}
        for kind, rows in entries.items():
            ranks = rankdata([r[0] for r in rows]) / max(len(rows), 1)
            percentile.update({(r[2], r[3]): float(q) for r, q in zip(rows, ranks)})
        mixed = dict(percentile)
        for c in components(base, json.loads(args.pairs.read_text())):
            if len({k for k, _ in c}) != len(c):
                continue
            for node in c:
                others = [percentile[n] for n in c if n != node and n in percentile]
                if node in percentile and others:
                    mixed[node] = (1 - args.view_mix) * percentile[node] + args.view_mix * float(np.median(others))
        entries = {kind: [(mixed[(r[2], r[3])], r[1], r[2], r[3]) for r in rows] for kind, rows in entries.items()}
    counts, scores = Counter(), {}
    for kind, rows in entries.items():
        n = round(sum(r[1] for r in rows) * (args.palette_scale if kind == 'palette' else args.gray_scale))
        order = sorted(rows, key=lambda r: (-r[0], not r[1]))
        winners = {(r[2], r[3]) for r in order[:n]}
        counts[f'{kind}_hotspots'] = n
        for s, was_hot, key, i in rows:
            scores.setdefault(key, {})[i] = s
            hot = (key, i) in winners
            o = base[key][i]
            if hot and not was_hot:
                eo = any(x['label'] == 'crack' for x in reason_eo.get(key.replace('/IR/', '/EO/'), []))
                f = module_features(ir_to_gray(images[key]), [o['points']])[0]
                base[key][i] = {'label': 'hotspot', 'points': o['points'], 'reason': sentences[cause(f[2], f[3], f[4], eo)]}
                counts[f'{kind}_promoted'] += 1
            elif was_hot and not hot:
                base[key][i] = {'label': 'solar_panel', 'points': o['points']}
                counts[f'{kind}_demoted'] += 1
    with open(args.out, 'x', encoding='utf-8') as stream:
        stream.write(json.dumps(base, ensure_ascii=False, allow_nan=False))
    args.out.with_suffix('.scores.json').write_text(json.dumps(scores))
    print(dict(counts), hashlib.sha256(args.out.read_bytes()).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='step', required=True)
    c = sub.add_parser('crops')
    for name in ('base', 'pairs', 'test_root', 'out_dir'):
        c.add_argument('--' + name.replace('_', '-'), type=Path, required=True)
    r = sub.add_parser('relabel')
    for name in ('base', 'reason_eo', 'matrix', 'test_root', 'out'):
        r.add_argument('--' + name.replace('_', '-'), type=Path, required=True)
    r.add_argument('--classifier', type=Path, action='append', required=True)
    r.add_argument('--palette-scale', type=float, default=1.0, help='multiply the base palette hotspot count')
    r.add_argument('--gray-scale', type=float, default=1.0, help='multiply the base gray hotspot count')
    r.add_argument('--pairs', type=Path, help='IR pairs for --view-mix')
    r.add_argument('--view-mix', type=float, default=0.0, help='weight of the other views\' median percentile')
    args = parser.parse_args()
    if args.step == 'relabel' and args.view_mix and not args.pairs:
        parser.error('--view-mix requires --pairs')
    (crops if args.step == 'crops' else relabel)(args)


if __name__ == '__main__':
    main()
