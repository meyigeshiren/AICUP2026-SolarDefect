"""Build EO candidates from the all-data EO detector's raw test output.

--mode cracks: keep the base EO panels; replace the base cracks by new-detector cracks with score
  >= --crack-threshold, removing base panels that overlap a new crack (IoU >= 0.5).
--mode union: keep base cracks and add unmatched new-detector cracks.
--mode all: replace every EO object by new-detector objects (panels >= --panel-threshold, cracks
  >= --crack-threshold); a crack suppresses overlapping panels.
Crack reasons: a new crack matching a base crack keeps that reason; others get the base's most
common crack reason. IR entries are copied unchanged.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from evaluate import iou, match, to_poly  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--raw', type=Path, required=True)
    parser.add_argument('--mode', choices=['cracks', 'all', 'union'], required=True)
    parser.add_argument('--crack-threshold', type=float, default=0.5)
    parser.add_argument('--panel-threshold', type=float, default=0.25)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    base = json.loads(args.base.read_text(encoding='utf-8'))
    raw = json.loads(args.raw.read_text(encoding='utf-8'))
    common = Counter(o['reason'] for k, v in base.items() if '/EO/' in k for o in v if o['label'] == 'crack')
    default = common.most_common(1)[0][0]
    counts = Counter()
    for key, objects in raw.items():
        old_cracks = [o for o in base[key] if o['label'] == 'crack']
        cracks = [o for o in objects if o['label'] == 'crack' and o['score'] >= args.crack_threshold]
        pairs = dict((j, i) for i, j in match([to_poly(o['points']) for o in old_cracks],
                                              [to_poly(o['points']) for o in cracks]))
        new_cracks = [{'label': 'crack', 'points': o['points'],
                       'reason': old_cracks[pairs[j]]['reason'] if j in pairs else default}
                      for j, o in enumerate(cracks)]
        counts['kept_reason'] += len(pairs)
        counts['new_cracks'] += len(cracks)
        if args.mode == 'union':
            # Keep every base crack; add only new cracks that do not match a base crack.
            new_cracks = [dict(o) for o in old_cracks] + [c for j, c in enumerate(new_cracks) if j not in pairs]
        if args.mode in ('cracks', 'union'):
            panels = [o for o in base[key] if o['label'] == 'solar_panel']
        else:
            panels = [{'label': 'solar_panel', 'points': o['points']} for o in objects
                      if o['label'] == 'solar_panel' and o['score'] >= args.panel_threshold]
        crack_polys = [to_poly(o['points']) for o in new_cracks]
        panels = [p for p in panels if all(iou(to_poly(p['points']), c)[0] < 0.5 for c in crack_polys)]
        base[key] = panels + new_cracks
    args.out.write_text(json.dumps(base, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    print(dict(counts), 'default reason:', default)


if __name__ == '__main__':
    main()
