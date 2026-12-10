"""Round-5 candidate assembly and pre-registered abort checks (docs/experiments/2026-12-04-round5.md).

Takes the IR of the round-5 relabel output (test_track_pseudo.py relabel on v61, fixed counts) and the EO
of the reference, checks that IR polygons are identical to the reference's, and counts against the reference:
  * hotspot total (must equal the reference's, split by rendering);
  * hotspot exchanges (label changes on the same polygon index) -- abort if > 80;
  * hotspot modules whose old or new sentence is H_bypass or H_cellcrack among changed modules
    (promotions, demotions, or reason changes) -- abort if > 20.
Writes the assembled candidate only to --out (a scratch path); the caller copies it to upload/ after
verify_submission_guard.py reports no error.
"""
import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from rootcause import categorize  # noqa: E402

RARE = {'H_bypass', 'H_cellcrack'}
MAX_EXCHANGES, MAX_RARE = 80, 20  # registered; not configurable
# Hotspot total and palette/gray split must equal the reference's (V81: 1,264 / 117 since 12-04).


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--relabel', type=Path, required=True)
    ap.add_argument('--reference', type=Path, required=True, help='current best submission (V81)')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--clusters', type=Path, required=True, help='test_clusters.json (palette flag per frame)')
    a = ap.parse_args()
    rd = lambda p: json.loads(p.read_text(encoding='utf-8'))
    r5, ref = rd(a.relabel), rd(a.reference)
    palette = rd(a.clusters)['palette']
    if set(r5) != set(ref):
        sys.exit('key mismatch between relabel output and reference')
    cand, trans, rare = {}, Counter(), Counter()
    for k in ref:
        if '/EO/' in k:
            cand[k] = ref[k]
            continue
        new, old = r5[k], ref[k]
        if [o['points'] for o in new] != [o['points'] for o in old]:
            sys.exit(f'IR polygon mismatch in {k}')
        cand[k] = new
        for o, n in zip(old, new):
            if o['label'] == n['label'] and o.get('reason') == n.get('reason'):
                continue
            oc = categorize(o['label'], o.get('reason') or '') if o['label'] == 'hotspot' else 'panel'
            nc = categorize(n['label'], n.get('reason') or '') if n['label'] == 'hotspot' else 'panel'
            trans[(oc, nc)] += 1
            flip = (oc == 'panel') != (nc == 'panel')  # promotion or demotion (registered definition)
            if flip and (oc in RARE or nc in RARE):
                rare[f'{oc}->{nc}'] += 1
    hot = sum(o['label'] == 'hotspot' for k, v in cand.items() if '/IR/' in k for o in v)
    split = Counter('palette' if palette[k.rsplit('/', 1)[-1]] else 'gray'
                    for k, v in cand.items() if '/IR/' in k for o in v if o['label'] == 'hotspot')
    # one exchange = one promotion paired with one demotion (counts are fixed), as round 4's "40 exchanges"
    promotions = sum(n for (oc, nc), n in trans.items() if oc == 'panel' and nc != 'panel')
    demotions = sum(n for (oc, nc), n in trans.items() if oc != 'panel' and nc == 'panel')
    exchanges = max(promotions, demotions)
    ref_split = Counter('palette' if palette[k.rsplit('/', 1)[-1]] else 'gray'
                        for k, v in ref.items() if '/IR/' in k for o in v if o['label'] == 'hotspot')
    ref_total = sum(ref_split.values())
    checks = {f'hotspot_total_{ref_total}': hot == ref_total, 'split_equals_reference': dict(split) == dict(ref_split),
              f'exchanges<={MAX_EXCHANGES}': exchanges <= MAX_EXCHANGES,
              f'rare_flips<={MAX_RARE}': sum(rare.values()) <= MAX_RARE}
    report = {'hotspots': hot, 'split': dict(split), 'reference_split': dict(ref_split), 'exchanges_vs_v70': exchanges, 'transitions': {f'{x}->{y}': n for (x, y), n in trans.items()},
              'rare_changes': dict(rare), 'rare_total': sum(rare.values()), 'checks': checks, 'pass': all(checks.values())}
    if report['pass']:
        text = json.dumps(cand, ensure_ascii=False, allow_nan=False)
        a.out.write_text(text, encoding='utf-8')
        report['sha256'] = hashlib.sha256(text.encode('utf-8')).hexdigest()
    a.out.with_suffix('.report.json').write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=1))
    if not report['pass']:
        sys.exit('ABORT: registered checks failed, no candidate written: '
                 + ', '.join(k for k, v in checks.items() if not v))


if __name__ == '__main__':
    main()
