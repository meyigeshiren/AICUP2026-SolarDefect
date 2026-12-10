"""Phase 2 A, diagnostic only: apply the LOSO cut-point settings, unchanged, to the test IR virtual sites.

No training, no submission file. For each test IR virtual site (diagnostic 3 K-Means clusters, k=4:
the pseudo-colour frames form one cluster, the gray frames the others; plus the pooled gray and
palette groups) it reports v70's hotspot count, the counts that `otsu`, `gap` and `gmm` from
`scripts/hotspot_cutpoints.py` would call on the stored v60/v70 module probabilities (same functions,
same fixed hyper-parameters), the guard's unimodal test (BIC, Ashman D), and self-training collapse
indicators: share of modules with p > 0.9 and p > 0.99, and multi-view consistency of the Otsu labels
(components of IR-registered views; share of components with any Otsu hotspot whose views are all
Otsu hotspots), next to the same consistency of v70's labels.

Caveat: the test probabilities come from v70's all-data 5-member round-3 ensemble, not the 2-member
round-1 fold ensembles used in LOSO, so the score scale is not identical.
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from diag_common import frame_id, load_groups, load_train_gt  # noqa: E402
from hotspot_cutpoints import gap_count, gmm_cut, gmm_fit, logit, otsu_cut, site_count  # noqa: E402
from multiview_vote import components  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--sub', type=Path, required=True, help='v70 submission')
    ap.add_argument('--scores', type=Path, required=True, help='v60 *.scores.json (v70 IR = v60 IR)')
    ap.add_argument('--clusters', type=Path, required=True, help='test_clusters.json (diagnostic 3)')
    ap.add_argument('--pairs', type=Path, required=True, help='pairs_test.json')
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    import hashlib
    sha = {str(f): hashlib.sha256(f.read_bytes()).hexdigest() for f in (a.sub, a.scores, a.clusters, a.pairs)}
    sub = json.loads(a.sub.read_text(encoding='utf-8'))
    scores = json.loads(a.scores.read_text(encoding='utf-8'))
    cl = json.loads(a.clusters.read_text(encoding='utf-8'))
    # guard cap as in LOSO, now with all four training hotspot sites: median training hotspot rate
    groups, gt_ir = load_groups(), load_train_gt('IR')
    rates = []
    for g in ('G01', 'G02', 'G03', 'G04'):
        objs = [o for k, v in gt_ir.items() if groups[frame_id(k)] == g for o in v]
        rates.append(sum(o['label'] == 'hotspot' for o in objs) / len(objs))
    cap_rate = float(np.median(rates))
    assign, palette = cl['assign']['IR'], cl['palette']
    ir_keys = sorted(k for k in sub if '/IR/' in k)
    assert set(assign) == set(ir_keys)
    assert {k.rsplit('/', 1)[-1] for k in ir_keys} <= set(palette)
    assert set(scores) <= set(ir_keys) and scores
    nodes = []  # (key, index, prob, v70 hotspot?)
    for k in ir_keys:
        for i, p in sorted(scores.get(k, {}).items(), key=lambda kv: int(kv[0])):
            i = int(i)
            assert 0 <= i < len(sub[k]), (k, i)
            nodes.append((k, i, float(p), sub[k][i]['label'] == 'hotspot'))
    unscored = [(k, i) for k in ir_keys for i in range(len(sub[k])) if str(i) not in scores.get(k, {})]
    unscored_hot = sum(sub[k][i]['label'] == 'hotspot' for k, i in unscored)
    sites = {f'cluster {c}': [n for n in nodes if assign[n[0]] == c] for c in sorted(set(assign.values()))}
    sites['all gray'] = [n for n in nodes if not palette[n[0].rsplit('/', 1)[-1]]]
    sites['all palette'] = [n for n in nodes if palette[n[0].rsplit('/', 1)[-1]]]
    sites['all IR'] = list(nodes)
    site_frames = {f'cluster {c}': {k for k in ir_keys if assign[k] == c} for c in sorted(set(assign.values()))}
    site_frames['all gray'] = {k for k in ir_keys if not palette[k.rsplit('/', 1)[-1]]}
    site_frames['all palette'] = {k for k in ir_keys if palette[k.rsplit('/', 1)[-1]]}
    site_frames['all IR'] = set(ir_keys)
    comps = [c for c in components(sub, json.loads(a.pairs.read_text(encoding='utf-8'))) if len({k for k, _ in c}) == len(c)]

    rows = {}
    for name, ns in sites.items():
        p = np.array([n[2] for n in ns])
        x = logit(p)
        if len(x) < 2:
            continue
        cap = int(round(cap_rate * len(x)))
        n_guard, info = site_count(x, 'otsu', cap, guard=True)  # same rule as LOSO otsu+guard
        _, g2 = gmm_fit(x)
        t_otsu = otsu_cut(x)
        otsu_hot = {(n[0], n[1]) for n, v in zip(ns, x) if v >= t_otsu}
        here = {(n[0], n[1]) for n in ns}
        v70_hot = {(n[0], n[1]) for n in ns if n[3]}
        mv = Counter()
        for c in comps:
            if not any(node in here for node in c):
                continue
            if not all(node in here for node in c):
                mv['excluded_partial'] += 1  # spans another site or contains unscored polygons
                continue
            for tag, hot in (('otsu', otsu_hot), ('v70', v70_hot)):
                h = [node in hot for node in c]
                mv[f'{tag}_any'] += any(h)
                mv[f'{tag}_all'] += all(h)
            mv['components'] += 1
        rows[name] = {
            'frames': len(site_frames[name]), 'scored_modules': len(ns),
            'palette_frame_share': float(np.mean([palette[k.rsplit('/', 1)[-1]] for k in site_frames[name]])),
            'v70': len(v70_hot), 'otsu': len(otsu_hot), 'otsu_guard': n_guard, 'cap': cap, 'gap': gap_count(x),
            'gmm': int((x >= gmm_cut(g2)).sum()), 'p_ge_0.5': int((p >= 0.5).sum()),
            'otsu_cut': t_otsu, 'gmm_cut': gmm_cut(g2), 'bic1': info['bic1'], 'bic2': info['bic2'],
            'bic1_le_bic2': info['bic1'] <= info['bic2'], 'ashman_d': info['ashman_d'], 'unimodal': info['unimodal'],
            'mv_excluded_partial': mv['excluded_partial'],
            'share_p_gt_0.9': float((p > 0.9).mean()), 'share_p_gt_0.99': float((p > 0.99).mean()),
            'otsu_v70_overlap': len(otsu_hot & v70_hot),
            'mv_components': mv['components'],
            'mv_otsu_all_given_any': mv['otsu_all'] / mv['otsu_any'] if mv['otsu_any'] else None,
            'mv_v70_all_given_any': mv['v70_all'] / mv['v70_any'] if mv['v70_any'] else None,
            'mv_otsu_any': mv['otsu_any'], 'mv_v70_any': mv['v70_any'],
        }
    out = {'input_sha256': sha, 'cap_rate': cap_rate, 'unscored_polygons': len(unscored),
           'unscored_v70_hotspots': unscored_hot, 'sites': rows}
    (a.out / 'test_otsu.json').write_text(json.dumps(out, indent=1), encoding='utf-8')
    f = lambda v, n=3: '–' if v is None else (f'{v:.{n}f}' if isinstance(v, float) else str(v))
    md = [f'沒有分數的 v70 IR 多邊形 {len(unscored)} 個（其中熱點 {unscored_hot}）；guard 上限比例 = 訓練 4 案場熱點率中位數 '
          f'{cap_rate:.4f}。', '',
          '| 虛擬案場 | 張數 | 偽彩色張數比例 | 有分數模組 | v70 熱點 | Otsu | Otsu+guard（上限） | 重疊 | gap | gmm | p≥0.5 | '
          '單峰（BIC1≤BIC2／D） | p>0.9 比例 | p>0.99 比例 | 多視角元件（跨群排除） | Otsu 一致率（n） | v70 一致率（n） |',
          '|' + ' --- |' * 17]
    for name, r in rows.items():
        md.append(f"| {name} | {r['frames']} | {f(r['palette_frame_share'], 2)} | {r['scored_modules']} | {r['v70']} | "
                  f"{r['otsu']} | {r['otsu_guard']}（{r['cap']}） | "
                  f"{r['otsu_v70_overlap']} | {r['gap']} | {r['gmm']} | {r['p_ge_0.5']} | "
                  f"{r['unimodal']}（{r['bic1_le_bic2']}／{r['ashman_d']:.2f}） | {f(r['share_p_gt_0.9'], 4)} | "
                  f"{f(r['share_p_gt_0.99'], 4)} | {r['mv_components']}（{r['mv_excluded_partial']}） | {f(r['mv_otsu_all_given_any'])}（{r['mv_otsu_any']}） | "
                  f"{f(r['mv_v70_all_given_any'])}（{r['mv_v70_any']}） |")
    (a.out / 'test_otsu.md').write_text('\n'.join(md) + '\n', encoding='utf-8')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
