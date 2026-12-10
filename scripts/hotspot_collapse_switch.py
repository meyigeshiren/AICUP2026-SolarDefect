"""Otsu with a self-training collapse switch, on the 3-seed LOSO OOF (CPU only, no training).

Pre-registered in docs/experiments/2026-12-01-hotspot-calibration.md (section "預先登記 B").
Per held-out site and seed, using only that site's scores:
  n_self = Otsu count on self-trained logits (Tiny+Small seed s mean, as hotspot_cutpoints.py);
  n_base = Otsu count on base logits (ConvNeXt-Tiny seed 0 without pseudo-labels or MMD; ONE shared set
           of base weights for all three seeds);
  collapse if n_self / max(n_base, 1) > tau -> hotspots = Otsu on sqrt(p_base * p_self) in probability
  space; otherwise Otsu on the self-trained logits.
tau in {1.5, 2, 3, 5}; main analysis picks tau per held-out site on the other three (3-seed mean F1,
ties -> smallest tau); fixed-tau results are reported for sensitivity.
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from diag_common import frame_id, load_groups, load_train_gt, per_group_stats  # noqa: E402
from diag_oof_audit import HOT_SITES, cause_of, module_table  # noqa: E402
from hotspot_cutpoints import (SEEDS, V70_GRAY_RATE, build_site_polys, label, logit, otsu_cut,  # noqa: E402
                               member_paths, seed_scores)

TAUS = [1.5, 2.0, 3.0, 5.0]
BASE = 'pseudo_tracks_20261128/base/{g}/IR_val_latest.npz'


def base_scores(runs):
    out = {}
    for g in HOT_SITES:
        z = np.load(runs / BASE.format(g=g))
        assert set(z['groups'].tolist()) == {g}
        out[g] = (z['frames'], z['probabilities'][:, 1], z['labels'])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--runs', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    groups, gt_ir = load_groups(), load_train_gt('IR')
    raw_by_site = {g: json.loads((a.runs / f'ir_folds_base_20261124/base_{g}/validation_raw.json')
                                 .read_text(encoding='utf-8')) for g in HOT_SITES}
    loso_gt = {k: v for k, v in gt_ir.items() if groups[frame_id(k)] in HOT_SITES}
    assert set(loso_gt) == {k for g in HOT_SITES for k in raw_by_site[g]}
    true_n = {g: sum(o['label'] == 'hotspot' for k in raw_by_site[g] for o in gt_ir[k]) for g in HOT_SITES}
    b_scores = base_scores(a.runs)
    b_table = module_table(b_scores, gt_ir)
    b_polys = build_site_polys(raw_by_site, gt_ir, b_table)

    # F[tau][seed] -> per-site stats; decisions recorded per (tau, seed, site)
    F, decisions = defaultdict(dict), defaultdict(dict)
    for seed in SEEDS:
        s_scores = seed_scores(a.runs, seed)
        for g in HOT_SITES:  # base and self-trained OOF rows describe the same modules
            assert (s_scores[g][0] == b_scores[g][0]).all() and (s_scores[g][2] == b_scores[g][2]).all(), g
        s_table = module_table(s_scores, gt_ir)
        s_polys = build_site_polys(raw_by_site, gt_ir, s_table)
        for tau in TAUS:
            hot, info = {}, {}
            for g in HOT_SITES:
                sp, bp = s_polys[g], b_polys[g]
                assert [x[3] for x in sp] == [x[3] for x in bp]  # same polygons, same GT match
                assert [x[2] >= 0 for x in sp] == [x[2] >= 0 for x in bp]
                idx = [i for i, x in enumerate(sp) if x[2] >= 0]
                ps = np.array([sp[i][2] for i in idx])
                pb = np.array([bp[i][2] for i in idx])
                xs, xb = logit(ps), logit(pb)
                n_self = int((xs >= otsu_cut(xs)).sum())
                n_base = int((xb >= otsu_cut(xb)).sum())
                collapse = n_self / max(n_base, 1) > tau
                if collapse:
                    gm = np.sqrt(pb * ps)
                    chosen = gm >= otsu_cut(gm)
                else:
                    chosen = xs >= otsu_cut(xs)
                hot[g] = {idx[j] for j in np.flatnonzero(chosen)}
                info[g] = {'n_self': n_self, 'n_base': n_base, 'collapse': bool(collapse), 'count': len(hot[g])}
            st = per_group_stats(loso_gt, label(s_polys, raw_by_site, hot), groups, ['hotspot'], cause_of)['hotspot']
            F[tau][seed] = st
            decisions[tau][seed] = info

    def pooled(choice, sites=HOT_SITES):
        """Pooled F1-TIoU per seed when site g uses tau choice[g] (re-aggregated from per-site sums)."""
        out = []
        for s in SEEDS:
            R = sum(F[choice[g]][s][g]['R'] * F[choice[g]][s][g]['gt'] for g in sites)
            P = sum(F[choice[g]][s][g]['P'] * F[choice[g]][s][g]['pred'] for g in sites)
            ngt = sum(F[choice[g]][s][g]['gt'] for g in sites)
            npr = sum(F[choice[g]][s][g]['pred'] for g in sites)
            r, p = R / ngt, (P / npr if npr else 0.0)
            out.append(2 * r * p / (r + p) if r + p > 0 else 0.0)
        return out

    for t in TAUS:  # re-aggregation must reproduce per_group_stats' own ALL row
        assert np.allclose(pooled({g: t for g in HOT_SITES}), [F[t][s]['ALL']['F1_TIoU'] for s in SEEDS])
    nested = {}
    for g in HOT_SITES:  # pooled 3-seed mean F1 over the other three sites; ties -> smallest tau
        others = [x for x in HOT_SITES if x != g]
        nested[g] = max(TAUS, key=lambda t: (round(float(np.mean(pooled({o: t for o in others}, others))), 12), -t))

    variants = {'nested': nested, **{f'tau={t}': {g: t for g in HOT_SITES} for t in TAUS}}
    summary = {}
    for name, choice in variants.items():
        allf = pooled(choice)
        row = {'ALL': {'mean': float(np.mean(allf)), 'std': float(np.std(allf, ddof=1))}, 'tau': choice}
        for g in HOT_SITES:
            f = [F[choice[g]][s][g]['F1_TIoU'] for s in SEEDS]
            c = [decisions[choice[g]][s][g]['count'] for s in SEEDS]
            row[g] = {'mean': float(np.mean(f)), 'std': float(np.std(f, ddof=1)), 'count_mean': float(np.mean(c)),
                      'collapse_calls': sum(decisions[choice[g]][s][g]['collapse'] for s in SEEDS),
                      'n_self': [decisions[choice[g]][s][g]['n_self'] for s in SEEDS],
                      'n_base': decisions[choice[g]][SEEDS[0]][g]['n_base']}
        summary[name] = row
    import hashlib
    files = [a.runs / BASE.format(g=g) for g in HOT_SITES]
    files += [a.runs / pth.format(g=g) for sd in SEEDS for pth in member_paths(sd) for g in HOT_SITES]
    sha = {str(f.relative_to(a.runs)): hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    (a.out / 'collapse_switch.json').write_text(json.dumps({'true_n': true_n, 'input_sha256': sha, 'summary': summary,
                                                           'v70_gray_rate': V70_GRAY_RATE}, indent=1),
                                                encoding='utf-8')
    md = ['真實熱點數：' + '，'.join(f'{g} {true_n[g]}' for g in HOT_SITES) + '。base 為單一共用權重。', '',
          '| 變體 | τ（G01/G02/G03/G04） | 整體 F1 | ' +
          ' | '.join(f'{g} F1／數量／判崩潰次數（n_self；n_base）' for g in HOT_SITES) + ' |',
          '|' + ' --- |' * (3 + len(HOT_SITES))]
    for name, r in summary.items():
        cells = [f"{r[g]['mean']:.3f} ± {r[g]['std']:.3f}／{r[g]['count_mean']:.1f}／{r[g]['collapse_calls']}/3"
                 f"（{','.join(map(str, r[g]['n_self']))}；{r[g]['n_base']}）" for g in HOT_SITES]
        md.append(f"| {name} | {'/'.join(str(r['tau'][g]) for g in HOT_SITES)} | "
                  f"{r['ALL']['mean']:.3f} ± {r['ALL']['std']:.3f} | " + ' | '.join(cells) + ' |')
    (a.out / 'collapse_switch.md').write_text('\n'.join(md) + '\n', encoding='utf-8')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
