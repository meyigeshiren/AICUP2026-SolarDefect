"""Geometry vs counting headroom of F1-TIoU on the diagnostic-1 LOSO OOF (CPU, no training).

For a class with R = sum r(g) / n_gt and P = sum s(p) / n_pred, the matched pairs (IoU >= 0.5)
contribute tp_r = sum of their r(g) and tp_s = sum of their s(p). "Perfect geometry" sets every
matched pair to r = s = 1 and keeps everything else (misses, false alarms, partial overlaps of
unmatched objects) unchanged:
    R* = R + (TP - tp_r) / n_gt,   P* = P + (TP - tp_s) / n_pred.
"Perfect counting" keeps the matched geometry but removes every FN and FP (R = tp_r / TP,
P = tp_s / TP). The total-score effect of one class is 0.7 x dF1 / 3 (F1_TIoU averages three classes;
the panel class mixes EO and IR, so each modality's share is reported separately).
"""
import argparse
import json
from pathlib import Path


def f1(r, p):
    return 2 * r * p / (r + p) if r + p > 0 else 0.0


def headroom(row):
    tp, ngt, npred = row['tp'], row['gt'], row['pred']
    if not tp:
        return None
    tp_r, tp_s = row['tp_mean_r'] * tp, row['tp_mean_s'] * tp
    base = row['F1_TIoU']
    geo = f1(row['R'] + (tp - tp_r) / ngt, row['P'] + (tp - tp_s) / npred)
    cnt = f1(tp_r / tp, tp_s / tp)
    return {'F1': base, 'F1_geometry_perfect': geo, 'gain_geometry': geo - base,
            'F1_counting_perfect': cnt, 'gain_counting': cnt - base,
            'total_score_gain_geometry': 0.7 * (geo - base) / 3, 'tp_mean_iou': row['tp_mean_iou']}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--audit', type=Path, required=True, help='docs/diagnostics/v70_audit_outputs/oof_audit.json')
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    d = json.loads(a.audit.read_text(encoding='utf-8'))
    picks = [('IR solar_panel (LOSO G01-G04, fold detector +0.5 px)', 'IR_selftrain_xsite', 'solar_panel'),
             ('IR geometry, class-agnostic (dev split G01/G03/G09/G12)', 'IR_dev960_panel_geometry', 'solar_panel'),
             ('IR hotspot (true-count labels, geometry only)', 'IR_selftrain_count', 'hotspot'),
             ('EO solar_panel (G01+G07, zoom + transplant chain)', 'EO_chain_zoom050_plus_tp085', 'solar_panel'),
             ('EO crack (G01+G07 chain; 8 matched)', 'EO_chain_zoom050_plus_tp085', 'crack')]
    rows = {}
    for name, var, cls in picks:
        rows[name] = headroom(d[var][cls]['ALL'])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rows, indent=1), encoding='utf-8')
    md = ['| 類別（來源） | F1 | TP 平均 IoU | 幾何完美 F1 | 幾何增益 | 總分增益上限（0.7×Δ/3） | 計數完美 F1 | 計數增益 |',
          '| --- | --- | --- | --- | --- | --- | --- | --- |']
    for name, r in rows.items():
        if r is None:
            md.append(f'| {name} | – | – | – | – | – | – | – |')
            continue
        md.append(f"| {name} | {r['F1']:.3f} | {r['tp_mean_iou']:.3f} | {r['F1_geometry_perfect']:.3f} | "
                  f"{r['gain_geometry']:+.3f} | {r['total_score_gain_geometry']:+.4f} | "
                  f"{r['F1_counting_perfect']:.3f} | {r['gain_counting']:+.3f} |")
    a.out.with_suffix('.md').write_text('\n'.join(md) + '\n', encoding='utf-8')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
