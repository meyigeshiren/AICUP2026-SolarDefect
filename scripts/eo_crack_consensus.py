"""Add to a base submission only the extra cracks that two other detectors agree on.

A new crack (score >= --threshold) from detector A is added when detector B also has a crack at
IoU >= 0.5 and no base crack matches it. Overlapping base panels (IoU >= 0.5) are removed.
Reasons follow swap_eo_detector: the base's most common crack reason.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from evaluate import iou, match, to_poly  # noqa: E402


def cracks(objects, threshold):
    return [o for o in objects if o['label'] == 'crack' and o['score'] >= threshold]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--raw-a', type=Path, required=True)
    parser.add_argument('--raw-b', type=Path, required=True)
    parser.add_argument('--threshold', type=float, default=0.5)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    base = json.loads(args.base.read_text(encoding='utf-8'))
    raw_a = json.loads(args.raw_a.read_text(encoding='utf-8'))
    raw_b = json.loads(args.raw_b.read_text(encoding='utf-8'))
    reason = Counter(o['reason'] for k, v in base.items() if '/EO/' in k for o in v
                     if o['label'] == 'crack').most_common(1)[0][0]
    added = 0
    for key in raw_a:
        a, b = cracks(raw_a[key], args.threshold), cracks(raw_b[key], args.threshold)
        agreed = {i for i, _ in match([to_poly(o['points']) for o in a], [to_poly(o['points']) for o in b])}
        old = [o for o in base[key] if o['label'] == 'crack']
        known = {j for _, j in match([to_poly(o['points']) for o in old], [to_poly(a[i]['points']) for i in sorted(agreed)])}
        extra = [a[i] for n, i in enumerate(sorted(agreed)) if n not in known]
        if not extra:
            continue
        polys = [to_poly(o['points']) for o in extra]
        base[key] = [o for o in base[key] if o['label'] != 'solar_panel'
                     or all(iou(to_poly(o['points']), p)[0] < 0.5 for p in polys)]
        base[key] += [{'label': 'crack', 'points': o['points'], 'reason': reason} for o in extra]
        added += len(extra)
    args.out.write_text(json.dumps(base, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    print({'added': added})


if __name__ == '__main__':
    main()
