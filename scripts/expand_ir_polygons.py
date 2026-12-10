"""Expand every valid IR polygon of a submission outward by a fixed distance (Codex round 8, v44).

The mask exporter traces pixel-centre contours, so exported module polygons sit slightly inside the
annotated outline. Each IR polygon with at least three points and area > 1 px^2 is buffered outward with
a mitred join (shapely), clipped to the IR frame [0,640] x [0,512], and written back with the same number
of vertices when the result is still a simple polygon. Labels and reasons are copied unchanged. EO
entries, two-point rectangles, degenerate polygons and polygons whose buffer is not a single polygon are
left as they are and counted.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
from shapely.geometry import Polygon, box

FRAME = box(0, 0, 640, 512)


def expand(points, distance):
    p = Polygon(points)
    if len(points) < 3 or not p.is_valid or p.area <= 1:
        return None
    grown = p.buffer(distance, join_style='mitre', mitre_limit=10).intersection(FRAME)
    if grown.geom_type != 'Polygon' or grown.is_empty:
        return None
    coords = np.asarray(grown.exterior.coords)[:-1]
    return [[round(float(x), 3), round(float(y), 3)] for x, y in coords]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--distance', type=float, default=0.5)
    parser.add_argument('--hotspot-distance', type=float, help='distance for hotspots (default: --distance)')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    base = json.loads(args.base.read_text(encoding='utf-8'))
    counts, area_ratio = Counter(), []
    for key, objects in base.items():
        if '/IR/' not in key:
            continue
        for o in objects:
            d = args.hotspot_distance if o['label'] == 'hotspot' and args.hotspot_distance is not None else args.distance
            new = expand(o['points'], d)
            if new is None:
                counts['unchanged_' + o['label']] += 1
                continue
            area_ratio.append(Polygon(new).area / Polygon(o['points']).area)
            o['points'] = new
            counts['expanded_' + o['label']] += 1
            counts[f'vertices_{len(new)}'] += 1
    with open(args.out, 'x', encoding='utf-8') as stream:
        stream.write(json.dumps(base, ensure_ascii=False, allow_nan=False))
    print(dict(counts), 'median area ratio', float(np.median(area_ratio)),
          hashlib.sha256(args.out.read_bytes()).hexdigest())


if __name__ == '__main__':
    main()
