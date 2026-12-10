"""Phase 1, diagnostic 4a: why v68 text fell from 1.0 to 0.798 (no training, no inference).

Compares v68 with v60/v70 object by object (same polygon order is asserted), lists the reason library
and its use, the label/reason transitions, the rendering of every changed frame, and the local
sentence x cause BERTScore proxy matrix (`work/reason_matrix.json`, training references per inferred
cause). Official cause groups and references are private, so the matrix is a proxy.

A sensitivity table solves the harmonic mean: with official F1_TEXT = (raw - 0.30) / 0.40, v68 0.79757
implies raw = 0.619; given the own-cause proxy score of the sentence used for each cause, it reports
the mean that one cause would need to fall to for raw to reach that value with all others unchanged.
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import cv2

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from diag_common import ROOT  # noqa: E402
from rootcause import CATEGORIES, categorize  # noqa: E402


def cat(o):
    return categorize(o['label'], o.get('reason') or '') if o['label'] != 'solar_panel' else 'panel'


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--v60', type=Path, default=ROOT / 'upload' / 'v60_v53_round3_mmd_ens.json')
    ap.add_argument('--v68', type=Path, default=ROOT / 'upload' / 'v68_v60_thermal040_gray.json')
    ap.add_argument('--v70', type=Path, default=ROOT / 'upload' / 'v70_v60_testbg_cracks085.json')
    ap.add_argument('--matrix', type=Path, default=ROOT / 'work' / 'reason_matrix.json')
    ap.add_argument('--test-root', type=Path, default=ROOT / 'data' / '9_30_test_set')
    ap.add_argument('--v68-text', type=float, default=0.79757, help='official F1_TEXT of v68 (Public)')
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    load = lambda p: json.loads(p.read_text(encoding='utf-8'))
    v60, v68, v70 = load(a.v60), load(a.v68), load(a.v70)
    matrix = load(a.matrix)['matrix']
    res, md = {}, []

    lib = {}
    for name, sub in [('v60', v60), ('v68', v68), ('v70', v70)]:
        lib[name] = Counter((o['label'], o.get('reason')) for v in sub.values() for o in v if o['label'] != 'solar_panel')
    res['library_identical_v68_v70'] = set(lib['v68']) == set(lib['v70'])
    res['library'] = {n: [[l, r, c, categorize(l, r or '')] for (l, r), c in sorted(c_.items())] for n, c_ in lib.items()}

    trans = Counter()
    changed_frames = {}
    for key in v60:
        x, y = v60[key], v68[key]
        if x == y:
            continue
        assert len(x) == len(y), key
        for i, (p, q) in enumerate(zip(x, y)):
            assert p['points'] == q['points'], (key, i)
            if p != q:
                trans[(cat(p), cat(q))] += 1
                changed_frames.setdefault(key, []).append(i)
    render = {}
    for key in changed_frames:
        im = cv2.imread(str(a.test_root / key))
        if im is None:
            raise RuntimeError(key)
        from ir_promote import is_palette
        render[key] = 'palette' if is_palette(im) else 'gray'
    res['changed_frames'] = len(changed_frames)
    res['changed_objects'] = sum(trans.values())
    res['changed_frames_by_rendering'] = dict(Counter(render.values()))
    res['transitions'] = [[f, t, n] for (f, t), n in trans.most_common()]
    eo_same = all(v60[k] == v68[k] for k in v60 if '/EO/' in k)
    res['v68_eo_equals_v60_eo'] = eo_same

    # proxy cross-scores of the sentences in use
    used = {}  # most frequent v70 sentence per inferred cause (C_surface uses two sentences)
    for (l, r), n in sorted(lib['v70'].items(), key=lambda kv: kv[1]):
        used[categorize(l, r or '')] = r
    res['sentence_by_cause'] = used
    cross = {c: {k: matrix[s][k] for k in CATEGORIES} for c, s in used.items() if s in matrix}
    res['proxy_cross_scores'] = cross
    own = {c: cross[c][c] for c in cross}
    raw_v68 = 0.30 + 0.40 * a.v68_text
    sens = {}
    hot = sorted(c for c in own if c.startswith('H_'))
    for name, cats in [('all causes in use', sorted(own)), ('hotspot causes only', hot)]:
        for c in cats:
            rest = sum(1 / own[k] for k in cats if k != c)
            need = 1 / (len(cats) / raw_v68 - rest) if len(cats) / raw_v68 - rest > 0 else None
            sens[f'{name} ({len(cats)}): {c}'] = need
    res['raw_v68'] = raw_v68
    res['sensitivity_single_cause_mean_needed'] = sens
    (a.out / 'v68_text.json').write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')

    f = lambda v: '–' if v is None else f'{v:.3f}'
    md += [f"v68 與 v60 差異：{res['changed_objects']} 個物件、{res['changed_frames']} 張影像，"
           f"影像畫面分佈 {res['changed_frames_by_rendering']}；EO 與 v60 相同：{eo_same}；"
           f"v68 句型庫與 v70 相同：{res['library_identical_v68_v70']}。", '',
           '| 變更（原 → 新，依句子推定成因） | 物件數 |', '| --- | --- |']
    md += [f'| {fr} → {to} | {n} |' for fr, to, n in res['transitions']]
    md += ['', '每類成因所用句子對各成因訓練參考句的 BERTScore 代理分數（列：句子所屬成因；欄：GT 成因）：', '',
           '| 句子 \\ 參考 | ' + ' | '.join(CATEGORIES) + ' |', '|' + ' --- |' * (len(CATEGORIES) + 1)]
    for c in CATEGORIES:
        if c in cross:
            md.append(f'| {c} | ' + ' | '.join(f(cross[c][k]) for k in CATEGORIES) + ' |')
    md += ['', f'v68 官方 F1_TEXT {a.v68_text} → raw = {raw_v68:.3f}。若其他成因維持代理自身分數，單一成因的平均需降到：', '',
           '| 假設 | 需降到的平均 s |', '| --- | --- |']
    md += [f'| {k} | {f(v)} |' for k, v in sens.items()]
    (a.out / 'v68_text.md').write_text('\n'.join(md) + '\n', encoding='utf-8')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
