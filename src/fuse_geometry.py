"""Fuse same-image model polygons while preserving every base label and reason.

This transform never reads GT. Validation must be run separately on held-out data.
"""
import argparse
import copy
import json
from pathlib import Path

from shapely.strtree import STRtree
from evaluate import to_poly, iou


def fuse(base, outlines, min_iou=0.7):
    if set(base) != set(outlines):
        raise ValueError('Prediction image keys must match exactly')
    if not 0 < min_iou <= 1:
        raise ValueError('min_iou must be in (0, 1]')
    output = copy.deepcopy(base)
    changed = 0
    for key, objects in output.items():
        candidates = []
        for index, obj in enumerate(outlines[key]):
            geom = to_poly(obj['points'])
            if geom is not None:
                candidates.append((index, geom))
        tree = STRtree([geom for _, geom in candidates])
        pairs = []
        for index, obj in enumerate(objects):
            geom = to_poly(obj['points'])
            if geom is None:
                continue
            for item in tree.query(geom):
                other, polygon = candidates[int(item)]
                overlap = iou(geom, polygon)[0]
                if overlap >= min_iou:
                    pairs.append((-overlap, index, other))
        used_base, used_new = set(), set()
        for _, index, other in sorted(pairs):
            if index in used_base or other in used_new:
                continue
            used_base.add(index)
            used_new.add(other)
            new_points = outlines[key][other]['points']
            if objects[index]['points'] != new_points:
                objects[index]['points'] = copy.deepcopy(new_points)
                changed += 1
    # A geometry-only model disagreement must never silently change recognition or text.
    for key in base:
        assert len(output[key]) == len(base[key])
        for original, updated in zip(base[key], output[key]):
            assert {k: v for k, v in original.items() if k != 'points'} == {k: v for k, v in updated.items() if k != 'points'}
    return output, changed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', type=Path, required=True)
    ap.add_argument('--outlines', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--min-iou', type=float, default=0.7)
    a = ap.parse_args()
    if a.out.resolve() in {a.base.resolve(), a.outlines.resolve()}:
        raise ValueError('Output must not overwrite either input')
    base = json.loads(a.base.read_text(encoding='utf-8'))
    outlines = json.loads(a.outlines.read_text(encoding='utf-8'))
    output, changed = fuse(base, outlines, a.min_iou)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(output, ensure_ascii=False), encoding='utf-8')
    print(json.dumps({'images': len(output), 'changed_polygons': changed, 'labels_and_reasons_preserved': True}))


if __name__ == '__main__':
    main()
