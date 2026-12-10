"""Build a voted EO crack list from several detectors' raw outputs.

Detections (class crack, score >= --low) are clustered by IoU >= 0.5 across models, at most one per
model. A cluster passes when at least --votes models agree and the maximum score is >= --high.
The output raw file keeps the highest-scoring polygon of each passing cluster with score 1.0 so the
existing union script adds exactly these cracks.
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from evaluate import iou, to_poly  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', type=Path, action='append', required=True)
    parser.add_argument('--low', type=float, default=0.8)
    parser.add_argument('--high', type=float, default=0.85)
    parser.add_argument('--votes', type=int, default=2)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    raws = [json.loads(p.read_text()) for p in args.raw]
    output, passed = {}, 0
    for key in raws[0]:
        items = []
        for m, raw in enumerate(raws):
            items += [(o['score'], m, o, to_poly(o['points'])) for o in raw[key]
                      if o['label'] == 'crack' and o['score'] >= args.low]
        items.sort(key=lambda x: -x[0])
        clusters = []
        for score, m, obj, poly in items:
            for cluster in clusters:
                if m not in cluster['models'] and iou(poly, cluster['poly'])[0] >= 0.5:
                    cluster['models'].add(m)
                    break
            else:
                clusters.append({'poly': poly, 'obj': obj, 'models': {m}, 'score': score})
        good = [c for c in clusters if len(c['models']) >= args.votes and c['score'] >= args.high]
        output[key] = [dict(c['obj'], score=1.0) for c in good]
        passed += len(good)
    args.out.write_text(json.dumps(output))
    print({'clusters_passed': passed})


if __name__ == '__main__':
    main()
