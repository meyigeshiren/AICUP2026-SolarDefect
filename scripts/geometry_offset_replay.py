"""Replay an outward polygon offset on saved held-out predictions against training GT.

For each distance, every valid prediction polygon of the chosen labels (two-point boxes become
rectangles) is buffered with a mitred join and clipped to the frame; TIoU per class is computed with
src/evaluate.py (no text). Keys look like 'test/IR/image/train_0003.jpg'; GT comes from
<train-root>/<MOD>/label/<frame>.json.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from shapely.geometry import Polygon, box

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from evaluate import evaluate  # noqa: E402

SIZE = {'IR': (640, 512), 'EO': (1920, 1080)}


def offset(points, distance, frame):
    p = np.asarray(points, float)
    if len(p) == 2:
        p = np.array([p.min(0), [p.max(0)[0], p.min(0)[1]], p.max(0), [p.min(0)[0], p.max(0)[1]]])
    g = Polygon(p)
    if len(p) < 3 or not g.is_valid or g.area <= 1:
        return points
    grown = g.buffer(distance, join_style='mitre', mitre_limit=10).intersection(frame)
    if grown.geom_type != 'Polygon' or grown.is_empty:
        return points
    return np.asarray(grown.exterior.coords)[:-1].tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pred', type=Path, required=True)
    parser.add_argument('--train-root', type=Path, required=True)
    parser.add_argument('--mod', choices=sorted(SIZE), required=True)
    parser.add_argument('--labels', nargs='+', default=['solar_panel', 'hotspot', 'crack'])
    parser.add_argument('--distances', type=float, nargs='+', default=[-0.5, 0, 0.25, 0.5, 0.75, 1, 1.5, 2, 3])
    args = parser.parse_args()
    pred = {k: v for k, v in json.loads(args.pred.read_text(encoding='utf-8')).items() if f'/{args.mod}/' in k}
    gt = {}
    for key in pred:
        label = args.train_root / args.mod / 'label' / (Path(key).stem + '.json')
        gt[key] = [{'label': s['label'], 'points': s['points']}
                   for s in json.loads(label.read_text(encoding='utf-8'))['shapes']]
    frame = box(0, 0, *SIZE[args.mod])
    print('frames', len(pred), 'labels', args.labels)
    for d in args.distances:
        moved = {k: [dict(o, points=offset(o['points'], d, frame)) if o['label'] in args.labels else o for o in v]
                 for k, v in pred.items()}
        r = evaluate(gt, moved, text=False)
        print(f'd={d:+.2f}', ' '.join(f'{c}={r["TIoU_" + c]:.5f}' for c in ('solar_panel', 'hotspot', 'crack')), flush=True)


if __name__ == '__main__':
    main()
