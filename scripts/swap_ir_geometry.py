"""Swap IR polygons for a new detector's polygons, keeping the base submission's hotspot decisions.

Every new polygon (raw detector output, any confidence) starts as solar_panel, as in the 960-pixel
transfer mode; base hotspots are assigned to one-to-one matched new polygons. With
--add-native-hotspots T, new polygons the detector itself calls hotspot with score >= T are also
promoted. EO entries are copied from the base. Reasons are left empty for rule assignment later.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from evaluate import match, to_poly  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--raw', type=Path, required=True, help='new detector output keyed like the submission')
    parser.add_argument('--add-native-hotspots', type=float)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    base = json.loads(args.base.read_text(encoding='utf-8'))
    raw = json.loads(args.raw.read_text(encoding='utf-8'))
    counts = Counter()
    for key, objects in raw.items():
        hot = [o for o in base[key] if o['label'] == 'hotspot']
        pairs = match([to_poly(o['points']) for o in hot], [to_poly(o['points']) for o in objects])
        promoted = {j for _, j in pairs}
        counts['base_hotspots'] += len(hot)
        counts['transferred'] += len(promoted)
        if args.add_native_hotspots is not None:
            native = {j for j, o in enumerate(objects) if o['label'] == 'hotspot' and o['score'] >= args.add_native_hotspots}
            counts['native_added'] += len(native - promoted)
            promoted |= native
        base[key] = [{'label': 'hotspot' if j in promoted else 'solar_panel', 'points': o['points']}
                     for j, o in enumerate(objects)]
    args.out.write_text(json.dumps(base, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    print(dict(counts))


if __name__ == '__main__':
    main()
