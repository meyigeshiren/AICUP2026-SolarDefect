"""Phase 2 A: unsupervised per-site hotspot cut-points, compared on 3-seed LOSO (no test labels, no training).

For each replicate seed s in {0, 1, 2} the module OOF hotspot probability is the mean of a ConvNeXt-Tiny
and a ConvNeXt-Small fold classifier trained with that seed (MMD 0.01 + held-out-site multi-view
pseudo-labels, round 1; seed 0 = the runs used in diagnostic 1). Geometry is diagnostic 1's LOSO fold
detector polygons (+0.5 px); a polygon gets the probability of the GT module it matches (IoU >= 0.5);
unmatched polygons stay solar_panel and are not part of the site's score distribution.

Every cut-point uses ONLY the held-out site's own logits (logit of the ensemble mean, clipped at
1e-6). Hyper-parameters are fixed here, before any result was seen:
  gmm    2-component 1-D Gaussian mixture (random_state 0, n_init 5); cut = point between the two means
         where the weighted densities cross; hotspot = logit >= cut.
  otsu   Otsu's threshold on a 256-bin histogram of the logits.
  gap    largest gap between consecutive sorted logits among the top GAP_TOP (20%) of modules;
         hotspots = modules above the gap.
Unimodal / low-hotspot guard (variants with suffix `+guard`), conditions fixed in advance:
  unimodal if BIC(1 component) <= BIC(2 components) or Ashman's D < 2 between the two components;
  then the site gets the conservative fallback: modules with p >= 0.5, at most CAP modules.
  In every case the count is capped at CAP = round(r * n), where r is the median hotspot rate of the
  OTHER training hotspot sites (nested: the held-out site's labels are never used).
Baselines: `xsite` (F1-optimal module threshold pooled over the other three sites, diagnostic 1),
`v70rate` (fixed share 0.0121 of modules = v70's gray-frame hotspot share on test, the rule v70 applies
to gray frames), `oracle` (true count; optimistic upper bound).
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from diag_common import ROOT, frame_id, load_groups, load_train_gt, per_group_stats  # noqa: E402
from diag_oof_audit import HOT_SITES, cause_of, f1_threshold, module_table  # noqa: E402
from evaluate import iou, to_poly  # noqa: E402
from expand_ir_polygons import expand  # noqa: E402

SEEDS = [0, 1, 2]
GAP_TOP = 0.20
V70_GRAY_RATE = 143 / 11791  # diagnostic 2: v70 hotspots / modules on gray test frames
METHODS = ['gmm', 'otsu', 'gap']


def member_paths(seed):
    if seed == 0:
        return ['pseudo_tracks_20261128/fix1/mmd_w0.01_pseudo/{g}/IR_val_latest.npz',
                'pseudo_tracks_20261128/small/mmd_pseudo/{g}/IR_val_latest.npz']
    return [f'calib_seeds_20261201/tiny/s{seed}/{{g}}/IR_val_latest.npz',
            f'calib_seeds_20261201/small/s{seed}/{{g}}/IR_val_latest.npz']


def seed_scores(runs, seed):
    out = {}
    for g in HOT_SITES:
        probs, frames, labels = [], None, None
        for path in member_paths(seed):
            z = np.load(runs / path.format(g=g))
            if frames is None:
                frames, labels = z['frames'], z['labels']
            assert (z['frames'] == frames).all() and (z['labels'] == labels).all(), (path, g)
            assert set(z['groups'].tolist()) == {g}, (path, g)
            probs.append(z['probabilities'][:, 1])
        out[g] = (frames, np.mean(probs, axis=0), labels)
    return out


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def gmm_fit(x):
    from sklearn.mixture import GaussianMixture
    x = x.reshape(-1, 1)
    g1 = GaussianMixture(1, random_state=0).fit(x)
    g2 = GaussianMixture(2, random_state=0, n_init=5).fit(x)
    return g1, g2


def gmm_cut(g2):
    m = g2.means_.ravel()
    s = np.sqrt(g2.covariances_.ravel())
    w = g2.weights_.ravel()
    lo, hi = np.argsort(m)
    grid = np.linspace(m[lo], m[hi], 2001)
    dens = lambda k: w[k] * np.exp(-0.5 * ((grid - m[k]) / s[k]) ** 2) / s[k]
    diff = dens(hi) - dens(lo)
    # first upward sign change between the means; none (hi already dominates at m[lo], or never
    # overtakes) -> no clean hotspot mode, cut at the upper mean
    up = np.flatnonzero((diff[:-1] < 0) & (diff[1:] >= 0))
    return float(grid[up[0] + 1]) if len(up) else float(m[hi])


def otsu_cut(x):
    if len(x) == 0 or np.ptp(x) == 0:
        return float('inf')
    hist, edges = np.histogram(x, bins=256)
    hist = hist.astype(float)
    centers = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(hist)
    w1 = w0[-1] - w0
    m0 = np.cumsum(hist * centers) / np.maximum(w0, 1)
    m1 = (np.sum(hist * centers) - np.cumsum(hist * centers)) / np.maximum(w1, 1)
    between = w0 * w1 * (m0 - m1) ** 2
    if between[:-1].max() <= 0:
        return float('inf')
    return float(edges[int(np.argmax(between[:-1])) + 1])


def gap_count(x):
    xs = np.sort(x)[::-1]
    if len(xs) < 2:
        return 0
    top = min(len(xs), max(2, int(np.ceil(GAP_TOP * len(xs)))))
    gaps = xs[:top - 1] - xs[1:top]
    if gaps.max() <= 0:
        return 0
    return int(np.argmax(gaps)) + 1


def site_count(x, method, cap, guard):
    """Number of hotspots to call in one site from its logits only."""
    info = {}
    if len(x) < 2:
        return 0, {'raw': 0, 'unimodal': True, 'ashman_d': float('nan')}
    if method == 'gmm' or guard:
        g1, g2 = gmm_fit(x)
        m = g2.means_.ravel()
        s = np.sqrt(g2.covariances_.ravel())
        d = abs(m[0] - m[1]) * np.sqrt(2 / (s[0] ** 2 + s[1] ** 2))
        info.update(bic1=float(g1.bic(x.reshape(-1, 1))), bic2=float(g2.bic(x.reshape(-1, 1))), ashman_d=float(d))
        info['unimodal'] = bool(info['bic1'] <= info['bic2'] or d < 2)
    if method == 'gmm':
        n = int((x >= gmm_cut(g2)).sum())
    elif method == 'otsu':
        n = int((x >= otsu_cut(x)).sum())
    elif method == 'gap':
        n = gap_count(x)
    else:
        raise ValueError(method)
    info['raw'] = n
    if guard:
        if info['unimodal']:
            n = int((x >= 0).sum())  # p >= 0.5
        n = min(n, cap)
    return n, info


def build_site_polys(raw_by_site, gt_ir, table):
    """[(key, points, prob)] per site; prob -1 for polygons that match no GT module."""
    out = {}
    for g in HOT_SITES:
        polys = []
        for key, objects in raw_by_site[g].items():
            gts = [to_poly(o['points']) for o in gt_ir[key]]
            for o in objects:
                pts = expand(o['points'], 0.5) or o['points']
                q = to_poly(pts)
                best, best_j = 0.0, None
                for j, gp in enumerate(gts):
                    v = iou(q, gp)[0]
                    if v > best:
                        best, best_j = v, j
                polys.append((key, pts, table[(frame_id(key), best_j)] if best >= 0.5 else -1.0, best_j if best >= 0.5 else None))
        out[g] = polys
    return out


def label(site_polys, raw_by_site, hot_idx):
    pred = {}
    for g in HOT_SITES:
        for i, (key, pts, _, _) in enumerate(site_polys[g]):
            pred.setdefault(key, []).append({'label': 'hotspot' if i in hot_idx[g] else 'solar_panel', 'points': pts})
        for key in raw_by_site[g]:
            pred.setdefault(key, [])
    return pred


def top_k(polys, k):
    ranked = sorted((i for i, p in enumerate(polys) if p[2] >= 0), key=lambda i: -polys[i][2])
    return set(ranked[:k])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--runs', type=Path, required=True)
    ap.add_argument('--seeds', type=int, nargs='+', default=SEEDS)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    assert len(a.seeds) == len(set(a.seeds)), 'duplicate seeds'
    a.out.mkdir(parents=True, exist_ok=True)
    groups = load_groups()
    gt_ir = load_train_gt('IR')
    raw_by_site = {g: json.loads((a.runs / f'ir_folds_base_20261124/base_{g}/validation_raw.json').read_text())
                   for g in HOT_SITES}
    loso_gt = {k: v for k, v in gt_ir.items() if groups[frame_id(k)] in HOT_SITES}
    assert set(loso_gt) == {k for g in HOT_SITES for k in raw_by_site[g]}
    true_n = {g: sum(o['label'] == 'hotspot' for k in raw_by_site[g] for o in gt_ir[k]) for g in HOT_SITES}
    gt_rate = {g: true_n[g] / sum(len(gt_ir[k]) for k in raw_by_site[g]) for g in HOT_SITES}
    variants = ['xsite', 'v70rate', 'oracle'] + METHODS + [m + '+guard' for m in METHODS]
    results = defaultdict(dict)  # variant -> seed -> {site: row, 'ALL': row, counts}
    for seed in a.seeds:
        scores = seed_scores(a.runs, seed)
        table = module_table(scores, gt_ir)
        polys = build_site_polys(raw_by_site, gt_ir, table)
        for v in variants:
            hot, counts, infos = {}, {}, {}
            for g in HOT_SITES:
                p = polys[g]
                scored = np.array([x[2] for x in p if x[2] >= 0])
                others = [s for s in HOT_SITES if s != g]
                cap = int(round(np.median([gt_rate[s] for s in others]) * len(scored)))
                if v == 'xsite':
                    thr = f1_threshold(np.concatenate([scores[s][1] for s in others]),
                                       np.concatenate([scores[s][2] for s in others]))
                    hot[g] = {i for i, x in enumerate(p) if x[2] >= 0 and x[2] >= thr}
                elif v == 'v70rate':
                    hot[g] = top_k(p, int(round(V70_GRAY_RATE * len(scored))))
                elif v == 'oracle':
                    hot[g] = top_k(p, true_n[g])
                else:
                    method, guard = v.split('+')[0], v.endswith('+guard')
                    k, infos[g] = site_count(logit(scored), method, cap, guard)
                    hot[g] = top_k(p, k)
                counts[g] = len(hot[g])
            st = per_group_stats(loso_gt, label(polys, raw_by_site, hot), groups, ['hotspot'], cause_of)['hotspot']
            results[v][seed] = {'stats': st, 'counts': counts, 'info': infos}
    summary = {}
    for v in variants:
        row = {}
        for site in HOT_SITES + ['ALL']:
            f = [results[v][s]['stats'][site]['F1_TIoU'] for s in a.seeds]
            row[site] = {'mean': float(np.mean(f)), 'std': float(np.std(f, ddof=1)) if len(f) > 1 else 0.0}
            if site != 'ALL':
                c = [results[v][s]['counts'][site] for s in a.seeds]
                row[site].update(count_mean=float(np.mean(c)), count_err=float(np.mean(c) - true_n[site]))
        cr = defaultdict(lambda: [0, 0])
        for s in a.seeds:
            for c, (tp, n) in results[v][s]['stats']['ALL']['cause_recall'].items():
                cr[c][0] += tp
                cr[c][1] += n
        row['cause_recall'] = {c: round(tp / n, 3) for c, (tp, n) in cr.items()}
        summary[v] = row
    import hashlib
    inputs = [a.runs / pth.format(g=g) for s_ in a.seeds for pth in member_paths(s_) for g in HOT_SITES]
    inputs += [a.runs / f'ir_folds_base_20261124/base_{g}/validation_raw.json' for g in HOT_SITES]
    sha = {str(f.relative_to(a.runs)): hashlib.sha256(f.read_bytes()).hexdigest() for f in inputs}
    (a.out / 'cutpoints.json').write_text(json.dumps({'true_n': true_n, 'seeds': a.seeds, 'input_sha256': sha,
                                                    'summary': summary,
                                                    'detail': results}, indent=1, default=str), encoding='utf-8')
    md = [f"3-seed LOSO（seeds {a.seeds}），真實熱點數：" + '，'.join(f'{g} {true_n[g]}' for g in HOT_SITES), '',
          '| 方法 | 整體 F1-TIoU | ' + ' | '.join(f'{g} F1 | {g} 數量（誤差）' for g in HOT_SITES) + ' | 成因召回 |',
          '|' + ' --- |' * (3 + 2 * len(HOT_SITES))]
    for v in variants:
        r = summary[v]
        cells = [f"{r['ALL']['mean']:.3f} ± {r['ALL']['std']:.3f}"]
        for g in HOT_SITES:
            cells += [f"{r[g]['mean']:.3f} ± {r[g]['std']:.3f}", f"{r[g]['count_mean']:.1f}（{r[g]['count_err']:+.1f}）"]
        md.append(f'| {v} | ' + ' | '.join(cells) + ' | ' +
                  '，'.join(f'{c} {x:.2f}' for c, x in sorted(r['cause_recall'].items())) + ' |')
    md += ['', '單峰判定（guard）：']
    for s in a.seeds:
        md.append(f'seed {s}：' + '；'.join(f"{g} unimodal={results['gmm+guard'][s]['info'][g]['unimodal']} "
                                          f"D={results['gmm+guard'][s]['info'][g]['ashman_d']:.2f}"
                                          for g in HOT_SITES))
    (a.out / 'cutpoints.md').write_text('\n'.join(md) + '\n', encoding='utf-8')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
