"""Diagnostic only (no file): the POST-HOC tau=2 collapse switch applied to the test IR virtual sites.

tau=2 was chosen after seeing the LOSO results (docs/experiments/2026-12-01-hotspot-calibration.md,
section 登記 C). Per virtual site, using only that site's scores:
  n_self = logit Otsu count of the v60/v70 self-trained scores (`v60_*.scores.json`);
  n_base = logit Otsu count of the all-data base scores (`ctrl_v47_nopseudo_relabel.scores.json`,
           three ConvNeXt-Tiny seeds without pseudo-labels or MMD, same polygons as v70);
  ratio > 2 -> Otsu on sqrt(p_base * p_self) in probability space, else Otsu on self-trained logits.
Compared with v70 per site: promotions, demotions, demoted modules by the cause of their v70 sentence,
promoted modules by the project's thermal rule cause (`rule_reason_candidate.cause`, as the v52+
relabel would assign) and by the cause of the sentence that rule maps to, and the multi-view consistency
of the changed modules (registered IR components). Partitions: diagnostic-3 K-Means (k=4; palette is
one cluster) and, separately, gray vs palette.
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from diag_common import ROOT  # noqa: E402
from hotspot_cutpoints import logit, otsu_cut  # noqa: E402
from multiview_vote import components  # noqa: E402
from rootcause import categorize  # noqa: E402

TAU = 2.0


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--sub', type=Path, required=True)
    ap.add_argument('--self-scores', type=Path, required=True)
    ap.add_argument('--base-scores', type=Path, required=True)
    ap.add_argument('--clusters', type=Path, required=True)
    ap.add_argument('--pairs', type=Path, required=True)
    ap.add_argument('--reason-eo', type=Path, required=True, help='EO source for the crack term of the rule')
    ap.add_argument('--matrix', type=Path, required=True)
    ap.add_argument('--test-root', type=Path, default=ROOT / 'data' / '9_30_test_set')
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    from rule_reason_candidate import best_sentences, cause
    from thermal import ir_to_gray, module_features
    rd = lambda p: json.loads(Path(p).read_text(encoding='utf-8'))
    sub, s_self, s_base, cl = rd(a.sub), rd(a.self_scores), rd(a.base_scores), rd(a.clusters)
    reason_eo, sentences = rd(a.reason_eo), best_sentences(rd(a.matrix)['matrix'])
    ir_keys = sorted(k for k in sub if '/IR/' in k)
    assert set(s_self) == set(s_base) <= set(ir_keys)
    nodes = []  # (key, idx, p_self, p_base)
    for k in ir_keys:
        assert set(s_self.get(k, {})) == set(s_base.get(k, {})), k
        for i in sorted(s_self.get(k, {}), key=int):
            assert 0 <= int(i) < len(sub[k])
            nodes.append((k, int(i), float(s_self[k][i]), float(s_base[k][i])))
    scored = {(n[0], n[1]) for n in nodes}
    unscored_hot = [(k, i) for k in ir_keys for i, o in enumerate(sub[k]) if o['label'] == 'hotspot'
                    and (k, i) not in scored]
    assert not unscored_hot, unscored_hot[:3]  # every v70 hotspot must carry both scores
    assign, palette = cl['assign']['IR'], cl['palette']
    pal = lambda k: palette[k.rsplit('/', 1)[-1]]
    partitions = {
        'kmeans_k4': {f'cluster {c}': [n for n in nodes if assign[n[0]] == c] for c in sorted(set(assign.values()))},
        'gray_vs_palette': {'gray': [n for n in nodes if not pal(n[0])], 'palette': [n for n in nodes if pal(n[0])]},
    }
    comps = [c for c in components(sub, rd(a.pairs)) if len(c) >= 2 and len({k for k, _ in c}) == len(c)
             and all(node in scored for node in c)]
    feat_cache = {}

    def rule_cause(k, i):
        if k not in feat_cache:
            im = cv2.imread(str(a.test_root / k))
            if im is None:
                raise RuntimeError(k)
            feat_cache[k] = ir_to_gray(im)
        f = module_features(feat_cache[k], [sub[k][i]['points']])[0]
        eo = any(x['label'] == 'crack' for x in reason_eo.get(k.replace('/IR/', '/EO/'), []))
        c = cause(f[2], f[3], f[4], eo)
        return c, categorize('hotspot', sentences[c])

    result = {}
    md = ['**τ=2 為事後規則，以下僅為診斷，不得據此產檔。**', '']
    for pname, sites in partitions.items():
        rows, new_hot_all = {}, set()
        v70_hot_all = {(k, i) for k in ir_keys for i, o in enumerate(sub[k]) if o['label'] == 'hotspot'} & scored
        for name, ns in sites.items():
            ps = np.array([n[2] for n in ns])
            pb = np.array([n[3] for n in ns])
            xs, xb = logit(ps), logit(pb)
            n_self = int((xs >= otsu_cut(xs)).sum())
            n_base = int((xb >= otsu_cut(xb)).sum())
            if n_base == 0:  # base calls nothing: infinite ratio when self calls anything
                ratio, switch = (None, n_self > 0)
            else:
                ratio = n_self / n_base
                switch = ratio > TAU
            chosen = (np.sqrt(pb * ps) >= otsu_cut(np.sqrt(pb * ps))) if switch else (xs >= otsu_cut(xs))
            new_hot = {(n[0], n[1]) for n, c in zip(ns, chosen) if c}
            here = {(n[0], n[1]) for n in ns}
            v70_hot = v70_hot_all & here
            new_hot_all |= new_hot
            demoted, promoted = v70_hot - new_hot, new_hot - v70_hot
            dem_cause = Counter(categorize('hotspot', sub[k][i].get('reason') or '') for k, i in demoted)
            pro_rule, pro_sent = Counter(), Counter()
            for k, i in sorted(promoted):
                rc, sc = rule_cause(k, i)
                pro_rule[rc] += 1
                pro_sent[sc] += 1
            rows[name] = {'frames': len({n[0] for n in ns}), 'modules': len(ns), 'n_self': n_self, 'n_base': n_base,
                          'ratio': ratio, 'ratio_str': 'inf' if ratio is None else f'{ratio:.2f}',
                          'switch': bool(switch), 'new_hotspots': len(new_hot),
                          'v70_hotspots': len(v70_hot), 'promoted': len(promoted), 'demoted': len(demoted),
                          'demoted_by_v70_sentence_cause': dict(dem_cause), 'promoted_by_rule_cause': dict(pro_rule),
                          'promoted_by_assigned_sentence_cause': dict(pro_sent)}
        changed = (v70_hot_all ^ new_hot_all) & {(n[0], n[1]) for ns in sites.values() for n in ns}
        mv = Counter(components_with_change=0, new_consistent=0, v70_consistent=0)
        for c in comps:
            if not any(node in changed for node in c):
                continue
            new = [node in new_hot_all for node in c]
            old = [node in v70_hot_all for node in c]
            mv['components_with_change'] += 1
            mv['new_consistent'] += int(all(new) or not any(new))
            mv['v70_consistent'] += int(all(old) or not any(old))
        n_mv = mv['components_with_change']
        mv_rates = {'new_consistent_rate': mv['new_consistent'] / n_mv if n_mv else None,
                    'v70_consistent_rate': mv['v70_consistent'] / n_mv if n_mv else None}
        result[pname] = {'sites': rows, 'changed_modules': len(changed), 'multiview': {**dict(mv), **mv_rates}}
        md += [f'### 切法 {pname}：變動模組 {len(changed)} 個；含變動模組的多視角元件 {mv["components_with_change"]} 個，'
               f'新標籤一致 {mv["new_consistent"]}（{(mv_rates["new_consistent_rate"] or 0):.3f}）、'
               f'v70 標籤一致 {mv["v70_consistent"]}（{(mv_rates["v70_consistent_rate"] or 0):.3f}）', '',
               '| 案場 | 張數 | 模組 | n_self | n_base | 比值 | 切換幾何平均 | 新熱點 | v70 熱點 | 升級 | 降級 | '
               '降級（v70 句子成因） | 升級（規則成因） | 升級（實際句子成因） |', '|' + ' --- |' * 14]
        def fmt(d):  # always show the rare causes, even at zero
            d = {'H_bypass': 0, 'H_cellcrack': 0, **d}
            return '、'.join(f'{k} {v}' for k, v in sorted(d.items()))
        for name, r in rows.items():
            md.append(f"| {name} | {r['frames']} | {r['modules']} | {r['n_self']} | {r['n_base']} | {r['ratio_str']} | "
                      f"{'是' if r['switch'] else '否'} | {r['new_hotspots']} | {r['v70_hotspots']} | {r['promoted']} | "
                      f"{r['demoted']} | {fmt(r['demoted_by_v70_sentence_cause'])} | {fmt(r['promoted_by_rule_cause'])} | "
                      f"{fmt(r['promoted_by_assigned_sentence_cause'])} |")
        md.append('')
    import hashlib
    result['input_sha256'] = {str(p): hashlib.sha256(Path(p).read_bytes()).hexdigest()
                              for p in (a.sub, a.self_scores, a.base_scores, a.clusters, a.pairs, a.reason_eo,
                                        a.matrix)}
    (a.out / 'test_collapse_switch.json').write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding='utf-8')
    (a.out / 'test_collapse_switch.md').write_text('\n'.join(md) + '\n', encoding='utf-8')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
