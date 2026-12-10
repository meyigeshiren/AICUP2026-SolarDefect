"""Give axis-aligned EO rectangles the oriented outline of a matching polygon (Codex round 8, v46).

For each EO frame, every axis-aligned rectangle of --base (two-point box, or four points forming an
axis-aligned box) is compared with the polygons of --outline in the same frame. When exactly one outline
polygon has IoU >= --min-iou with the rectangle and that polygon has IoU >= --min-iou with no other base
rectangle (a mutually unique match), the outline polygon is mapped by a per-axis affine scale from its own
bounding box onto the rectangle's bounding box, so the bounding extents stay those of the base. Labels and
reasons of the base are kept. IR entries and all other objects are unchanged.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
from shapely.geometry import Polygon, box
from shapely.strtree import STRtree


def rectangle(points):
    p = np.asarray(points, float)
    if len(p) == 2:
        return (*p.min(0), *p.max(0))
    if len(p) == 4:
        xs, ys = np.unique(np.round(p[:, 0], 6)), np.unique(np.round(p[:, 1], 6))
        if len(xs) == 2 and len(ys) == 2:
            return (*p.min(0), *p.max(0))
    return None


def shape(points):
    g = Polygon(points) if len(points) > 2 else box(*np.asarray(points, float).min(0), *np.asarray(points, float).max(0))
    return g if g.is_valid and g.area > 0 else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--outline', type=Path, required=True)
    parser.add_argument('--min-iou', type=float, default=0.70)
    parser.add_argument('--same-label', action='store_true', help='only match outlines with the same label')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    base = json.loads(args.base.read_text(encoding='utf-8'))
    outline = json.loads(args.outline.read_text(encoding='utf-8'))
    counts = Counter()
    for key, objects in base.items():
        if '/EO/' not in key:
            continue
        rects = {i: rectangle(o['points']) for i, o in enumerate(objects)}
        rects = {i: r for i, r in rects.items() if r is not None and r[2] > r[0] and r[3] > r[1]}
        candidates = [(j, o, shape(o['points'])) for j, o in enumerate(outline.get(key, [])) if len(o['points']) > 2]
        candidates = [c for c in candidates if c[2] is not None]
        if not rects or not candidates:
            continue
        tree = STRtree([c[2] for c in candidates])
        links = {}
        for i, r in rects.items():
            g = box(*r)
            for n in tree.query(g):
                j, o, poly = candidates[n]
                if args.same_label and o['label'] != objects[i]['label']:
                    continue
                inter = g.intersection(poly).area
                if inter / (g.area + poly.area - inter) >= args.min_iou:
                    links.setdefault(i, []).append(n)
        uses = Counter(n for found in links.values() for n in found)
        for i, found in links.items():
            if len(found) != 1 or uses[found[0]] != 1:
                counts['ambiguous_' + objects[i]['label']] += 1
                continue
            poly = np.asarray(candidates[found[0]][1]['points'], float)
            x0, y0, x1, y1 = rects[i]
            lo, hi = poly.min(0), poly.max(0)
            mapped = np.column_stack((x0 + (poly[:, 0] - lo[0]) * (x1 - x0) / (hi[0] - lo[0]),
                                      y0 + (poly[:, 1] - lo[1]) * (y1 - y0) / (hi[1] - lo[1])))
            if shape(mapped.tolist()) is None:
                counts['invalid_' + objects[i]['label']] += 1
                continue
            objects[i] = dict(objects[i], points=[[round(float(x), 3), round(float(y), 3)] for x, y in mapped])
            counts['changed_' + objects[i]['label']] += 1
        counts['rectangles'] += len(rects)
    with open(args.out, 'x', encoding='utf-8') as stream:
        stream.write(json.dumps(base, ensure_ascii=False, allow_nan=False))
    print(dict(counts), hashlib.sha256(args.out.read_bytes()).hexdigest())


if __name__ == '__main__':
    main()
