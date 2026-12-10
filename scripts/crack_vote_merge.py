"""Add EO cracks that several independent detectors agree on (multi-model k-of-n vote).

Each --raw file is {key: [{label, points, score}]} on the test EO frames (polygons or two-point boxes).
A candidate is a crack with score >= --min-score that overlaps no crack of --base (IoU < 0.3).
Candidates from different detectors are clustered (IoU >= --cluster-iou, same frame); a cluster is
accepted when at least --min-votes distinct detectors support it. An accepted cluster relabels the base
panel that overlaps its highest-scoring member most (IoU >= 0.5) as crack with --reason; without such a
panel it is skipped (no new polygons are added). Everything else is unchanged.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from evaluate import to_poly  # noqa: E402


def rect(points):
    if len(points) == 2:
        (x1, y1), (x2, y2) = points
        return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
    return points


def iou(a, b):
    inter = a.intersection(b).area
    return inter / (a.area + b.area - inter) if inter else 0.0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--raw', nargs='+', required=True, help='name=path pairs')
    parser.add_argument('--min-score', type=float, default=0.8)
    parser.add_argument('--min-votes', type=int, default=2)
    parser.add_argument('--cluster-iou', type=float, default=0.5)
    parser.add_argument('--reason', required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    base = json.loads(args.base.read_text(encoding='utf-8'))
    cracks = {k: [to_poly(rect(o['points'])) for o in v if o['label'] == 'crack'] for k, v in base.items() if '/EO/' in k}
    clusters = []
    for item in args.raw:
        name, path = item.split('=', 1)
        for key, objects in json.loads(Path(path).read_text()).items():
            for o in objects:
                if o['label'] != 'crack' or o.get('score', 0) < args.min_score:
                    continue
                p = to_poly(rect(o['points']))
                if p is None or any(q is not None and iou(p, q) >= 0.3 for q in cracks.get(key, [])):
                    continue
                for c in clusters:
                    if c['key'] == key and iou(c['poly'], p) >= args.cluster_iou:
                        c['votes'][name] = max(c['votes'].get(name, 0), o['score'])
                        if o['score'] > c['score']:
                            c['poly'], c['score'] = p, o['score']
                        break
                else:
                    clusters.append({'key': key, 'poly': p, 'score': o['score'], 'votes': {name: o['score']}})
    counts = Counter(clusters=len(clusters))
    for c in clusters:
        if len(c['votes']) < args.min_votes:
            continue
        counts['accepted'] += 1
        objects = base[c['key']]
        best = max(((iou(c['poly'], to_poly(rect(o['points']))), i) for i, o in enumerate(objects)
                    if o['label'] == 'solar_panel' and to_poly(rect(o['points'])) is not None), default=(0, None))
        if best[0] < 0.5:
            counts['no_panel'] += 1
            continue
        objects[best[1]] = {'label': 'crack', 'points': objects[best[1]]['points'], 'reason': args.reason}
        counts['relabelled'] += 1
        print(c['key'], {k: round(v, 2) for k, v in c['votes'].items()}, 'panel IoU %.2f' % best[0])
    with open(args.out, 'x', encoding='utf-8') as stream:
        stream.write(json.dumps(base, ensure_ascii=False, allow_nan=False))
    print(dict(counts), hashlib.sha256(args.out.read_bytes()).hexdigest())


if __name__ == '__main__':
    main()
