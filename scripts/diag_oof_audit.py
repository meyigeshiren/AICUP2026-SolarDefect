"""Phase 1, diagnostic 1: per-site (LOSO) error decomposition from EXISTING out-of-fold outputs.

No model is trained or run here. Sources (all saved earlier on the lab under --runs):

IR, hotspot + panel, sites G01-G04 (leave-one-site-out):
  * geometry: `ir_folds_base_20261124/base_<g>/validation_raw.json` (YOLO11m-seg 960 fold detector,
    seed 42, no transplants; every raw polygon kept, as in the 960 transfer mode), expanded 0.5 px (v44).
  * hotspot decision: fold-classifier probability of the GT module that the detector polygon matches
    (IoU >= 0.5); unmatched polygons stay solar_panel. Classifier arms (each seed 0, last epoch):
      - `selftrain`: mean of ConvNeXt-Tiny (`fix1/mmd_w0.01_pseudo/<g>`) and ConvNeXt-Small
        (`small/mmd_pseudo/<g>`), both MMD 0.01 + held-out-site multi-view pseudo-labels = the v60/v70
        classifier recipe at round 1 with 2 of its 5 members;
      - `base`: ConvNeXt-Tiny without pseudo-labels or MMD (`base/<g>`).
    Cut-offs: `xsite` = F1-optimal module threshold on the other three sites' OOF scores (no label of
    the held-out site is used); `count` = top-k polygons with k = true hotspot count of the site
    (mirrors v70's fixed-count relabel with a perfectly calibrated count; optimistic).
  * `native`: the fold detector's own labels.
IR, panel only, G01/G03/G09/G12: `ir_detector_l960_20261118/dev` (YOLO11l-seg 960 development split).
EO, crack + panel, G01 + G07 hidden together (one fold, YOLO11m-seg 1280, seed 42):
  `eo_zoom_20261123/dev_control`, `dev_zoom`, `eo_transplant_20261123/dev_tp`; chain = zoom
  (panels >= 0.25, cracks >= 0.5) + transplant cracks >= 0.85 added by the union rule of
  `swap_eo_detector.py`. EO Nov 4 detector (`20261104_022045_scale_detector`, G01/G03/G09/G12 held out),
  cracks >= 0.70, as an extra crack reference.

Also verifies `src/evaluate.py` against the worked examples of the official README section 5.
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from diag_common import (ROOT, frame_id, load_groups, load_train_gt, markdown_table,  # noqa: E402
                         per_group_stats)
from evaluate import evaluate, iou, to_poly  # noqa: E402
from expand_ir_polygons import expand  # noqa: E402
from rootcause import categorize  # noqa: E402

HOT_SITES = ['G01', 'G02', 'G03', 'G04']


def cause_of(o):
    return categorize(o['label'], o.get('reason') or '')


def readme_checks():
    """Official README section 5 worked example and section 3.1 invalid-polygon examples."""
    rect = lambda x1, y1, x2, y2: [[x1, y1], [x2, y2]]
    gt = {'a': [{'label': 'crack', 'points': rect(0, 0, 10, 10), 'reason': 'x'},
                {'label': 'crack', 'points': rect(20, 0, 30, 10), 'reason': 'x'}]}
    pred = {'a': [{'label': 'crack', 'points': rect(0, 0, 10, 8)},
                  {'label': 'crack', 'points': rect(0, 0, 10, 5)},
                  {'label': 'crack', 'points': rect(5, 0, 30, 10)}]}
    f1 = evaluate(gt, pred, text=False)['TIoU_crack']
    pred['a'].append({'label': 'crack', 'points': [[0, 0], [1, 1], [2, 2]]})
    f1_invalid = evaluate(gt, pred, text=False)['TIoU_crack']
    bowtie = to_poly([[0, 0], [10, 10], [10, 0], [0, 10]]).area
    from evaluate import tiou_image
    from diag_common import tiou_objects
    gs = [to_poly(o['points']) for o in gt['a']]
    ps = [to_poly(o['points']) for o in pred['a']]
    r, s = tiou_objects(gs, ps)
    same = all(abs(x - y) < 1e-12 for x, y in zip((sum(r), sum(s)), tiou_image(gs, ps)))
    return [
        ('README 5 worked example F1_crack = 0.4346', round(f1, 4), abs(f1 - 0.43457) < 5e-4),
        ('+ one collinear (invalid) polygon -> 0.364', round(f1_invalid, 4), abs(f1_invalid - 0.36364) < 5e-4),
        ('bow-tie polygon repaired by buffer(0) -> area 25', bowtie, abs(bowtie - 25) < 1e-9),
        ('diag_common.tiou_objects sums == evaluate.tiou_image', same, same),
    ]


def oof_scores(runs, arm):
    """{site: (frames[], probs[])} module-level OOF hotspot probabilities for one classifier arm."""
    paths = {'tiny': 'pseudo_tracks_20261128/fix1/mmd_w0.01_pseudo/{g}/IR_val_latest.npz',
             'small': 'pseudo_tracks_20261128/small/mmd_pseudo/{g}/IR_val_latest.npz',
             'base': 'pseudo_tracks_20261128/base/{g}/IR_val_latest.npz'}
    members = {'selftrain': ['tiny', 'small'], 'base': ['base']}[arm]
    out = {}
    for g in HOT_SITES:
        probs, frames, labels = [], None, None
        for m in members:
            z = np.load(runs / paths[m].format(g=g))
            if frames is None:
                frames, labels = z['frames'], z['labels']
            assert (z['frames'] == frames).all() and (z['labels'] == labels).all(), (m, g)
            assert set(z['groups'].tolist()) == {g}, (m, g)
            probs.append(z['probabilities'][:, 1])
        out[g] = (frames, np.mean(probs, axis=0), labels)
    return out


def module_table(scores, gt_ir):
    """{(frame, shape_index): prob}; rows of each npz follow the frame's GT shape order (src/crops.py)."""
    table = {}
    for g, (frames, probs, labels) in scores.items():
        count = defaultdict(int)
        for f, p, y in zip(frames.tolist(), probs.tolist(), labels.tolist()):
            j = count[f]
            count[f] += 1
            shapes = gt_ir[f'test/IR/image/{f}.jpg']
            assert int(shapes[j]['label'] == 'hotspot') == int(y), (f, j)
            table[(f, j)] = p
        for f, n in count.items():
            assert n == len(gt_ir[f'test/IR/image/{f}.jpg']), f
    return table


def f1_threshold(probs, labels):
    order = np.argsort(-probs)
    p, y = probs[order], labels[order].astype(bool)
    tp = np.cumsum(y)
    fp = np.cumsum(~y)
    f1 = 2 * tp / (tp + fp + y.sum())
    # Evaluate only at distinct-score boundaries (p >= thr keeps whole tied blocks); predict-none = inf.
    last = np.r_[p[1:] != p[:-1], True]
    if not last.any() or f1[last].max() <= 0:
        return float('inf')
    k = int(np.flatnonzero(last)[np.argmax(f1[last])])
    return float(p[k])


def hybrid_ir(raw_by_site, gt_ir, table, scores, mode):
    """Relabel fold-detector polygons with module OOF probabilities; returns predictions keyed like GT."""
    pred = {}
    for g in HOT_SITES:
        if mode == 'xsite':
            others = [s for s in HOT_SITES if s != g]
            thr = f1_threshold(np.concatenate([scores[s][1] for s in others]),
                               np.concatenate([scores[s][2] for s in others]))
        site_polys = []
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
                prob = table[(frame_id(key), best_j)] if best >= 0.5 else -1.0
                site_polys.append((key, pts, prob))
        if mode == 'count':
            k = sum(o['label'] == 'hotspot' for key in raw_by_site[g] for o in gt_ir[key])
            # rank only polygons matched to a GT module (score >= 0); report any shortfall
            ranked = sorted((i for i in range(len(site_polys)) if site_polys[i][2] >= 0),
                            key=lambda i: -site_polys[i][2])
            if len(ranked) < k:
                print(f'count mode {g}: only {len(ranked)} matched polygons for k={k}')
            hot = set(ranked[:k])
        else:
            hot = {i for i, (_, _, p) in enumerate(site_polys) if p >= thr}
        for i, (key, pts, _) in enumerate(site_polys):
            pred.setdefault(key, []).append({'label': 'hotspot' if i in hot else 'solar_panel', 'points': pts})
        for key in raw_by_site[g]:
            pred.setdefault(key, [])
    return pred


def eo_union(base, extra, crack_thr_base, crack_thr_extra, panel_thr=0.25):
    from evaluate import match
    out = {}
    for key, objects in base.items():
        cracks = [o for o in objects if o['label'] == 'crack' and o['score'] >= crack_thr_base]
        add = [o for o in extra.get(key, []) if o['label'] == 'crack' and o['score'] >= crack_thr_extra]
        if add:
            matched = {j for _, j in match([to_poly(o['points']) for o in cracks],
                                           [to_poly(o['points']) for o in add])}
            cracks = cracks + [o for j, o in enumerate(add) if j not in matched]
        cpolys = [to_poly(o['points']) for o in cracks]
        panels = [o for o in objects if o['label'] == 'solar_panel' and o['score'] >= panel_thr
                  and all(iou(to_poly(o['points']), c)[0] < 0.5 for c in cpolys)]
        out[key] = panels + cracks
    return out


def threshold(raw, crack_thr, panel_thr=0.25, labels=('solar_panel', 'crack', 'hotspot')):
    out = {}
    for key, objects in raw.items():
        out[key] = [o for o in objects if o['label'] in labels and
                    o['score'] >= (panel_thr if o['label'] == 'solar_panel' else crack_thr)]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--runs', type=Path, required=True, help='lab runs directory (~/SolarDefect/runs)')
    ap.add_argument('--out', type=Path, default=ROOT / 'docs' / 'diagnostics' / 'v70_oof_audit')
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    groups = load_groups()
    gt_ir = load_train_gt('IR')
    gt_eo = load_train_gt('EO')
    results, md = {}, []

    checks = readme_checks()
    results['readme_checks'] = checks
    md += ['### 評分程式核對（src/evaluate.py 對官方 README 算例）', '',
           '| 項目 | 本地結果 | 一致 |', '| --- | --- | --- |']
    md += [f'| {n} | {v} | {"是" if ok else "否"} |' for n, v, ok in checks] + ['']

    raw_by_site = {}
    for g in HOT_SITES:
        raw = json.loads((a.runs / f'ir_folds_base_20261124/base_{g}/validation_raw.json').read_text())
        assert {groups[frame_id(k)] for k in raw} == {g}, g
        raw_by_site[g] = raw
    loso_gt = {k: v for k, v in gt_ir.items() if groups[frame_id(k)] in HOT_SITES}
    assert set(loso_gt) == {k for g in HOT_SITES for k in raw_by_site[g]}

    variants = {}
    native = {}
    for g in HOT_SITES:
        for key, objects in raw_by_site[g].items():
            native[key] = [{'label': o['label'], 'points': expand(o['points'], 0.5) or o['points']}
                           for o in objects]
    variants['IR_native_detector'] = native
    for arm in ['selftrain', 'base']:
        scores = oof_scores(a.runs, arm)
        table = module_table(scores, gt_ir)
        for mode in ['xsite', 'count']:
            variants[f'IR_{arm}_{mode}'] = hybrid_ir(raw_by_site, gt_ir, table, scores, mode)
        # module-level OOF AP for reference
        from sklearn.metrics import average_precision_score
        results[f'module_ap_{arm}'] = {g: float(average_precision_score(scores[g][2], scores[g][1]))
                                       for g in HOT_SITES}
    for name, pred in variants.items():
        st = per_group_stats(loso_gt, pred, groups, ['hotspot', 'solar_panel'], cause_of)
        results[name] = st
    dev960 = json.loads((a.runs / 'ir_detector_l960_20261118/dev/validation_raw.json').read_text())
    dev960 = {k: [{'label': 'solar_panel', 'points': expand(o['points'], 0.5) or o['points']} for o in v]
              for k, v in dev960.items()}
    expect = {k for k in gt_ir if groups[frame_id(k)] in ('G01', 'G03', 'G09', 'G12')}
    assert set(dev960) == expect, len(set(dev960) ^ expect)
    dev_gt = {k: [dict(o, label='solar_panel') for o in gt_ir[k]] for k in dev960}
    results['IR_dev960_panel_geometry'] = per_group_stats(dev_gt, dev960, groups, ['solar_panel'])

    eo = {n: json.loads((a.runs / p).read_text()) for n, p in [
        ('control', 'eo_zoom_20261123/dev_control/validation_raw.json'),
        ('zoom', 'eo_zoom_20261123/dev_zoom/validation_raw.json'),
        ('tp', 'eo_transplant_20261123/dev_tp/validation_raw.json')]}
    eo_gt = {k: gt_eo[k] for k in eo['zoom']}
    expect = {k for k in gt_eo if groups[frame_id(k)] in ('G01', 'G07')}
    for name, raw in eo.items():
        assert set(raw) == expect, (name, len(set(raw) ^ expect))  # full held-out coverage
    eo_variants = {
        'EO_control_c050': threshold(eo['control'], 0.5),
        'EO_zoom_c050': threshold(eo['zoom'], 0.5),
        'EO_transplant_c085': threshold(eo['tp'], 0.85),
        'EO_chain_zoom050_plus_tp085': eo_union(eo['zoom'], eo['tp'], 0.5, 0.85),
    }
    for name, pred in eo_variants.items():
        results[name] = per_group_stats(eo_gt, pred, groups, ['crack', 'solar_panel'], cause_of)
    nov4 = json.loads((a.runs / '20261104_022045_scale_detector/validation_predictions.json').read_text())
    nov4_eo = {k: v for k, v in threshold(nov4, 0.70).items() if '/EO/' in k}
    expect = {k for k in gt_eo if groups[frame_id(k)] in ('G01', 'G03', 'G09', 'G12')}
    assert set(nov4_eo) == expect, len(set(nov4_eo) ^ expect)
    results['EO_nov4_c070'] = per_group_stats({k: gt_eo[k] for k in nov4_eo}, nov4_eo, groups,
                                              ['crack', 'solar_panel'], cause_of)

    import hashlib
    results['input_sha256'] = {str(f.relative_to(a.runs)): hashlib.sha256(f.read_bytes()).hexdigest()
                               for f in sorted(a.runs.glob('pseudo_tracks_20261128/*/*/G0[1-4]/IR_val_latest.npz'))
                               + sorted(a.runs.glob('pseudo_tracks_20261128/base/G0[1-4]/IR_val_latest.npz'))
                               + sorted(a.runs.glob('ir_folds_base_20261124/base_G0[1-4]/validation_raw.json'))}
    (a.out / 'oof_audit.json').write_text(json.dumps(results, ensure_ascii=False, indent=1, default=str),
                                          encoding='utf-8')
    titles = {
        'IR_selftrain_xsite': 'IR hotspot — 自我訓練分類器（Tiny+Small，MMD+偽標籤），跨案場門檻（主表）',
        'IR_selftrain_count': 'IR hotspot — 同上，固定數量＝真實熱點數（樂觀上限）',
        'IR_base_xsite': 'IR hotspot — 基礎分類器（無偽標籤/MMD），跨案場門檻',
        'IR_native_detector': 'IR hotspot — fold 偵測器原生標籤（無分類器）',
    }
    md += ['### IR 熱點（LOSO：G01–G04 各自留出）', '']
    md += ['模組層級 OOF AP：' + '；'.join(
        f"{arm} " + ', '.join(f"{g} {results[f'module_ap_{arm}'][g]:.3f}" for g in HOT_SITES)
        for arm in ['selftrain', 'base']), '']
    for name, title in titles.items():
        md += [markdown_table(results[name]['hotspot'], title), '']
        cr = results[name]['hotspot']['ALL']['cause_recall']
        md += ['成因別 TP/GT：' + '，'.join(f'{k} {v[0]}/{v[1]}' for k, v in cr.items()), '']
    md += [markdown_table(results['IR_selftrain_xsite']['solar_panel'], 'IR solar_panel — 主表設定'), '']
    md += [markdown_table(results['IR_dev960_panel_geometry']['solar_panel'],
                          'IR 模組幾何（類別無關，YOLO11l 960 開發切分，+0.5 px）'), '']
    md += ['### EO 裂痕（G01＋G07 一起留出，單一 fold）', '']
    for name in ['EO_chain_zoom050_plus_tp085', 'EO_zoom_c050', 'EO_transplant_c085', 'EO_control_c050']:
        md += [markdown_table(results[name]['crack'], f'EO crack — {name}'), '']
        cr = results[name]['crack']['ALL']['cause_recall']
        md += ['成因別 TP/GT：' + '，'.join(f'{k} {v[0]}/{v[1]}' for k, v in cr.items()), '']
    md += [markdown_table(results['EO_chain_zoom050_plus_tp085']['solar_panel'], 'EO solar_panel — chain'), '']
    md += [markdown_table(results['EO_nov4_c070']['crack'], 'EO crack — Nov 4 偵測器（G01/G03/G09/G12 留出）'), '']
    (a.out / 'oof_audit.md').write_text('\n'.join(md) + '\n', encoding='utf-8')
    print('\n'.join(md))
    print('all README checks pass:', all(ok for _, _, ok in checks))
    if not all(ok for _, _, ok in checks):
        sys.exit(1)


if __name__ == '__main__':
    main()
