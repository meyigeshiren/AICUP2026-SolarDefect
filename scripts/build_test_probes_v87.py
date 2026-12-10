"""Build two deadline test-upload probes on V81 from Codex's existing, automatic, unuploaded changes.

No training and no new model output; every change comes from saved Codex artefacts:
  IR  (a) boundary re-rank: experiments/v84_eo_loso/boundary_peer.json 'test' -> 12 pseudo-colour exchanges
          inside V81's 1,264 quota (rare causes protected by Codex). Promoted modules get the project's
          thermal rule sentence (rule_reason_candidate.cause, as every relabel since v52); demoted lose it.
      (b) V85a: V81 with V78's 29 gray hotspot outlines (upload/v85a_v81_hotspot_geometry.json, IR only).
  EO  EO absolute-0.40 rule promotions (promotion_review_abs040/review.json, 335 cards) restricted by an
      automatic cross-view rule: keep a K1 track only if EVERY registered view of it was promoted and it has
      at least N views (glare is view-dependent; a real crack should recur in every view). Promoted panels
      become cracks with the sentence v70 used for its added test-background cracks (already in V81).
Probe A = V81 + IR(a) + EO(N >= 9).   Probe B = V85a IR + EO(N >= 6).
IR and EO are scored independently (hotspot only on IR, crack only on EO), so each probe's per-class
Public scores attribute the IR and EO changes separately.
"""
import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import cv2

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'src'))
from rule_reason_candidate import best_sentences, cause  # noqa: E402
from thermal import ir_to_gray, module_features  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for n in ('v81', 'v85a', 'boundary', 'review', 'tracks', 'matrix', 'reason_eo', 'test_root', 'out_dir'):
        ap.add_argument('--' + n.replace('_', '-'), type=Path, required=True)
    a = ap.parse_args()
    rd = lambda p: json.loads(p.read_text(encoding='utf-8'))
    v81, v85a = rd(a.v81), rd(a.v85a)
    matrix = rd(a.matrix)['matrix']
    sentences = best_sentences(matrix)
    # Sentence v70 gave its 4 automatically added test-background cracks (v60 -> v70: C_surface 33 -> 37);
    # it is already in V81's library, so new cracks add no new sentence (text stayed 1.0 with it).
    hedge = '模組面板有局部實體損傷，表面已破損。'
    assert any(o.get('reason') == hedge for k, v in v81.items() if '/EO/' in k for o in v if o['label'] == 'crack')
    reason_eo = rd(a.reason_eo)
    log = {}

    # IR (a): boundary exchanges
    changes = rd(a.boundary)['test']['changes']
    ir_a = {k: [dict(o) for o in v] for k, v in v81.items() if '/IR/' in k}
    promo = [c for c in changes if c['rank'] > 1264 >= c['new_rank']]
    demo = [c for c in changes if c['rank'] <= 1264 < c['new_rank']]
    assert len(promo) == len(demo) == rd(a.boundary)['test']['exchanged'], (len(promo), len(demo))
    rc = Counter()
    for c in demo:
        o = ir_a[c['frame']][c['index']]
        assert o['label'] == 'hotspot', c
        ir_a[c['frame']][c['index']] = {'label': 'solar_panel', 'points': o['points']}
    for c in promo:
        o = ir_a[c['frame']][c['index']]
        assert o['label'] == 'solar_panel', c
        im = cv2.imread(str(a.test_root / c['frame']))
        f = module_features(ir_to_gray(im), [o['points']])[0]
        eo = any(x['label'] == 'crack' for x in reason_eo.get(c['frame'].replace('/IR/', '/EO/'), []))
        cz = cause(f[2], f[3], f[4], eo)
        rc[cz] += 1
        ir_a[c['frame']][c['index']] = {'label': 'hotspot', 'points': o['points'], 'reason': sentences[cz]}
    log['ir_a'] = {'promoted': len(promo), 'demoted': len(demo), 'promoted_rule_cause': dict(rc)}
    ir_b = {k: v for k, v in v85a.items() if '/IR/' in k}
    log['ir_b_frames_changed_vs_v81'] = sum(ir_b[k] != v81[k] for k in ir_b)
    assert all(v85a[k] == v81[k] for k in v81 if '/EO/' in k), 'V85a must keep V81 EO'

    # EO promotions by unanimous cross-view tracks
    cards = {(c['frame'], c['index']) for c in rd(a.review)['cards']}
    tracks = rd(a.tracks)

    def eo_with(min_views):
        eo = {k: [dict(o) for o in v] for k, v in v81.items() if '/EO/' in k}
        chosen = []
        for t in tracks:
            views = t['views']
            if len(views) >= min_views and all(v['promoted'] for v in views) and not t.get('ambiguous'):
                chosen += [(v['frame'], v['index']) for v in views]
        for fr, i in chosen:
            assert (fr, i) in cards, (fr, i)
            key = f'test/EO/image/{fr}'
            o = eo[key][i]
            assert o['label'] == 'solar_panel', (fr, i, o['label'])
            eo[key][i] = {'label': 'crack', 'points': o['points'], 'reason': hedge}
        return eo, len(chosen), len({fr for fr, _ in chosen})

    eo_a, na, fa = eo_with(9)
    eo_b, nb, fb = eo_with(6)
    log['eo_a'] = {'min_views': 9, 'added_cracks': na, 'frames': fa}
    log['eo_b'] = {'min_views': 6, 'added_cracks': nb, 'frames': fb}
    a.out_dir.mkdir(parents=True, exist_ok=True)
    for name, ir, eo in (('v87a_v81_irboundary12_eo9view', ir_a, eo_a), ('v87b_v85a_ir_eo6view', ir_b, eo_b)):
        sub = {k: (ir[k] if '/IR/' in k else eo[k]) for k in v81}
        assert list(sub) == list(v81)
        text = json.dumps(sub, ensure_ascii=False, allow_nan=False)
        p = a.out_dir / f'{name}.json'
        p.write_text(text, encoding='utf-8')
        log[name] = hashlib.sha256(text.encode('utf-8')).hexdigest()
    print(json.dumps(log, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
