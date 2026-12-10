"""Promote EO modules to crack when another registered view of the same scene supports a crack there.

Training EO labels are consistent across registered views (900 crack-crack vs 3 disagreements in 40,136
matched modules), so a crack seen in one view is evidence for the same module in the other.

Candidate pool: cracks from earlier detector variants (--candidates files), de-duplicated (IoU >= 0.5),
plus the base's own cracks. For every registered EO pair (multiview_pairs.py H_eo, both directions), a
pool polygon of frame A is mapped into frame B. Support for frame A's polygon exists when the mapped
polygon lies inside B and overlaps (IoU >= --support-iou) a pool polygon of B. Two kinds of promotion:
  rescue       a candidate of A that is not already a base crack and has support in B
  propagate    a base crack of B maps onto a base panel of A (IoU >= 0.5): the panel becomes crack
For a rescued candidate, the base panel of A that overlaps it most (IoU >= 0.5) becomes crack, keeping its
polygon; without such a panel the candidate polygon is appended as a crack. New cracks get --reason
(the hedge sentence used for v39's added cracks). Everything else is unchanged.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from evaluate import to_poly  # noqa: E402

FRAME = to_poly([[-10, -10], [1930, -10], [1930, 1090], [-10, 1090]])


def corners(points):
    if len(points) == 2:
        (x1, y1), (x2, y2) = points
        return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
    return points


def iou(a, b):
    inter = a.intersection(b).area
    return inter / (a.area + b.area - inter) if inter else 0.0


def warp(poly, H):
    pts = np.float32(poly.exterior.coords[:-1]).reshape(-1, 1, 2)
    return to_poly(cv2.perspectiveTransform(pts, H).reshape(-1, 2).tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--candidates', type=Path, nargs='+', required=True)
    parser.add_argument('--pairs', type=Path, required=True)
    parser.add_argument('--reason', required=True)
    parser.add_argument('--support-iou', type=float, default=0.3)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    base = json.loads(args.base.read_text(encoding='utf-8'))
    accepted = {k: [to_poly(corners(o['points'])) for o in v if o['label'] == 'crack'] for k, v in base.items() if '/EO/' in k}
    pool = {k: [p for p in v if p is not None] for k, v in accepted.items()}
    for path in args.candidates:
        for k, v in json.loads(path.read_text(encoding='utf-8')).items():
            if '/EO/' not in k:
                continue
            for o in v:
                p = to_poly(corners(o['points'])) if o['label'] == 'crack' else None
                if p is not None and all(iou(p, q) < 0.5 for q in pool.setdefault(k, [])):
                    pool[k].append(p)
    rescue, propagate = {}, set()
    for pair in json.loads(args.pairs.read_text()):
        H = np.array(pair['H_eo'])
        for a, b, M in ((pair['a'], pair['b'], H), (pair['b'], pair['a'], np.linalg.inv(H))):
            ka, kb = 'test/EO/image/' + a, 'test/EO/image/' + b
            for c in pool.get(ka, []):
                if any(c is q or iou(c, q) >= 0.5 for q in accepted.get(ka, []) if q is not None):
                    continue
                m = warp(c, M)
                if m is not None and m.within(FRAME) and any(iou(m, q) >= args.support_iou for q in pool.get(kb, [])):
                    rescue.setdefault(ka, []).append(c)
            Minv = np.linalg.inv(M)
            for q in accepted.get(kb, []):
                m = warp(q, Minv) if q is not None else None
                if m is None or not m.within(FRAME):
                    continue
                for i, o in enumerate(base[ka]):
                    p = to_poly(corners(o['points'])) if o['label'] == 'solar_panel' else None
                    if p is not None and iou(m, p) >= 0.5:
                        propagate.add((ka, i))
    counts = Counter()
    original = {k: [o['label'] for o in v] for k, v in base.items() if '/EO/' in k}  # choose panels before any relabel
    for ka, i in sorted(propagate):
        o = base[ka][i]
        base[ka][i] = {'label': 'crack', 'points': o['points'], 'reason': args.reason}
        counts['propagated'] += 1
    for ka, cands in rescue.items():
        done = []
        for c in cands:
            if any(iou(c, d) >= 0.5 for d in done):
                continue
            done.append(c)
            panels = [(iou(c, to_poly(corners(o['points']))), i) for i, o in enumerate(base[ka][:len(original[ka])])
                      if original[ka][i] == 'solar_panel' and to_poly(corners(o['points'])) is not None]
            best = max(panels, default=(0, None))
            if best[0] >= 0.5:
                o = base[ka][best[1]]
                if o['label'] != 'crack':  # a panel already propagated is relabelled once
                    base[ka][best[1]] = {'label': 'crack', 'points': o['points'], 'reason': args.reason}
                    counts['rescued_relabel'] += 1
            else:
                base[ka].append({'label': 'crack', 'points': [[round(x, 2), round(y, 2)] for x, y in c.exterior.coords[:-1]],
                                 'reason': args.reason})
                counts['rescued_append'] += 1
    with open(args.out, 'x', encoding='utf-8') as stream:
        stream.write(json.dumps(base, ensure_ascii=False, allow_nan=False))
    print(dict(counts), hashlib.sha256(args.out.read_bytes()).hexdigest())


if __name__ == '__main__':
    main()
