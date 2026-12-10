"""Phase 1, diagnostic 2: automatic pseudo-colour health check of the test IR frames (no training).

For every test IR frame:
  * pseudo-colour flag: the project's `ir_promote.is_palette` (foreground HSV saturation > 40) and an
    independent chroma flag (share of foreground pixels whose max-min channel spread exceeds 20);
  * RGB channel statistics on the foreground: mean |R-G|, |G-B|, |R-B| and Pearson correlations;
  * for pseudo-colour frames, nearest-neighbour matching of a fixed-seed pixel sample against 256-entry
    colour-map look-up tables (OpenCV INFERNO, HOT, JET, RAINBOW, PLASMA, MAGMA, TURBO, VIRIDIS and an
    approximate ironbow); per frame the best map, its mean distance and the share of pixels within 20.
v70 behaviour by rendering (gray vs pseudo-colour): hotspots per frame, hotspot share of modules, the
stored v60/v70 classifier probabilities (`*.scores.json` written by test_track_pseudo.py relabel; v70 IR
is byte-identical to v60 IR, checked here) and multi-view agreement over IR-registered pairs.
"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from diag_common import ROOT  # noqa: E402
from ir_promote import is_palette  # noqa: E402
from multiview_vote import components  # noqa: E402

SEED = 0
SAMPLE = 20000
MAPS = ['INFERNO', 'HOT', 'JET', 'RAINBOW', 'PLASMA', 'MAGMA', 'TURBO', 'VIRIDIS']
# Approximate FLIR-style ironbow (RGB control points); an approximation, not a vendor table.
IRONBOW = [(0.00, (0, 0, 0)), (0.10, (30, 0, 90)), (0.25, (100, 0, 150)), (0.40, (170, 20, 130)),
           (0.55, (220, 60, 60)), (0.70, (245, 120, 10)), (0.85, (255, 200, 40)), (1.00, (255, 255, 240))]


def luts():
    ramp = np.arange(256, dtype=np.uint8).reshape(-1, 1)
    out = {m: cv2.applyColorMap(ramp, getattr(cv2, f'COLORMAP_{m}')).reshape(256, 3).astype(np.float32)
           for m in MAPS}
    x = np.linspace(0, 1, 256)
    pos = [p for p, _ in IRONBOW]
    rgb = np.stack([np.interp(x, pos, [c[i] for _, c in IRONBOW]) for i in range(3)], axis=1)
    out['IRONBOW_approx'] = rgb[:, ::-1].astype(np.float32)  # BGR like OpenCV
    return out


def frame_stats(image, tables, rng):
    fg = image.max(axis=2) > 8
    px = image[fg].astype(np.float32)  # BGR
    if len(px) == 0:  # all background: no measurement, counted as gray by is_palette
        return {'foreground': 0, 'palette_project': False, 'palette_chroma': False, 'chroma_share': None,
                'corr_rg': None, 'corr_gb': None, 'corr_rb': None}
    b, g, r = px[:, 0], px[:, 1], px[:, 2]
    spread = px.max(axis=1) - px.min(axis=1)
    corr = lambda u, v: float(np.corrcoef(u, v)[0, 1]) if u.std() > 0 and v.std() > 0 else None
    out = {
        'foreground': int(fg.sum()),
        'palette_project': bool(is_palette(image)),
        'chroma_share': float((spread > 20).mean()),
        'mean_abs_rg': float(np.abs(r - g).mean()), 'mean_abs_gb': float(np.abs(g - b).mean()),
        'mean_abs_rb': float(np.abs(r - b).mean()),
        'corr_rg': corr(r, g), 'corr_gb': corr(g, b), 'corr_rb': corr(r, b),
    }
    out['palette_chroma'] = out['chroma_share'] > 0.2
    if out['palette_project'] or out['palette_chroma']:
        sample = px[rng.choice(len(px), size=min(SAMPLE, len(px)), replace=False)]
        fits = {}
        for name, lut in tables.items():
            d = np.sqrt(((sample[:, None, :] - lut[None, :, :]) ** 2).sum(axis=2)).min(axis=1)
            fits[name] = (float(d.mean()), float((d <= 20).mean()))
        best = min(fits, key=lambda k: fits[k][0])
        out.update(best_map=best, best_mean_dist=fits[best][0], best_within20=fits[best][1],
                   map_fits={k: round(v[0], 2) for k, v in fits.items()})
    return out


def quantiles(v):
    if not len(v):
        return None
    q = np.quantile(v, [0.1, 0.25, 0.5, 0.75, 0.9])
    return {'n': int(len(v)), 'mean': float(np.mean(v)), **{f'p{int(k * 100)}': float(x)
                                                           for k, x in zip([0.1, 0.25, 0.5, 0.75, 0.9], q)}}


def med(values):
    values = [v for v in values if v is not None]
    return float(np.median(values)) if values else None


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--test-root', type=Path, default=ROOT / 'data' / '9_30_test_set')
    ap.add_argument('--sub', type=Path, required=True, help='v70 submission')
    ap.add_argument('--v60', type=Path, required=True, help='v60 submission (scores.json source)')
    ap.add_argument('--scores', type=Path, required=True, help='v60 *.scores.json')
    ap.add_argument('--pairs', type=Path, required=True, help='pairs_test.json (IR homographies)')
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    sub = json.loads(a.sub.read_text(encoding='utf-8'))
    v60 = json.loads(a.v60.read_text(encoding='utf-8'))
    ir_keys = sorted(k for k in sub if '/IR/' in k)
    same_ir = all(sub[k] == v60[k] for k in ir_keys)
    scores = json.loads(a.scores.read_text())
    tables = luts()
    rng = np.random.default_rng(SEED)
    frames = {}
    for key in ir_keys:
        image = cv2.imread(str(a.test_root / key))
        if image is None:
            raise RuntimeError(key)
        st = frame_stats(image, tables, rng)
        objs = sub[key]
        st['hotspots'] = sum(o['label'] == 'hotspot' for o in objs)
        st['modules'] = len(objs)
        frames[key] = st
    kind = {k: 'palette' if v['palette_project'] else 'gray' for k, v in frames.items()}
    agree = Counter((v['palette_project'], v['palette_chroma']) for v in frames.values())

    summary = {'v70_ir_equals_v60_ir': same_ir, 'frames': len(frames),
               'flag_agreement(project,chroma)': {str(k): v for k, v in agree.items()}}
    by = {}
    for r in ['gray', 'palette']:
        ks = [k for k in ir_keys if kind[k] == r]
        hot = [frames[k]['hotspots'] for k in ks]
        mods = sum(frames[k]['modules'] for k in ks)
        p_all, p_hot, p_pan = [], [], []
        for k in ks:
            for i, s in scores.get(k, {}).items():
                assert int(i) < len(sub[k]), (k, i)
                p_all.append(s)
                (p_hot if sub[k][int(i)]['label'] == 'hotspot' else p_pan).append(s)
        by[r] = {
            'frames': len(ks), 'modules': mods, 'hotspots': int(sum(hot)),
            'hotspots_per_frame': float(np.mean(hot)) if hot else None,
            'hotspot_share_of_modules': sum(hot) / mods if mods else None,
            'frames_with_hotspot': int(sum(h > 0 for h in hot)),
            'prob_all': quantiles(p_all), 'prob_hotspot': quantiles(p_hot), 'prob_panel': quantiles(p_pan),
            'logit_all': quantiles(logit(p_all)) if p_all else None,
            'share_prob_gt_0.5': float(np.mean(np.asarray(p_all) > 0.5)) if p_all else None,
            'channel_corr_rg_median': med([frames[k]['corr_rg'] for k in ks]),
            'channel_corr_gb_median': med([frames[k]['corr_gb'] for k in ks]),
            'channel_corr_rb_median': med([frames[k]['corr_rb'] for k in ks]),
        }
    summary['by_rendering'] = by
    summary['frames_without_foreground'] = sum(v['foreground'] == 0 for v in frames.values())
    pal = [k for k in ir_keys if 'best_map' in frames[k]]
    maps = Counter(frames[k]['best_map'] for k in pal)
    summary['best_map_counts'] = dict(maps.most_common())
    per_map = {}
    for m in maps:
        ks = [k for k in pal if frames[k]['best_map'] == m]
        mods = sum(frames[k]['modules'] for k in ks)
        per_map[m] = {'frames': len(ks), 'mean_dist_median': float(np.median([frames[k]['best_mean_dist'] for k in ks])),
                      'within20_median': float(np.median([frames[k]['best_within20'] for k in ks])),
                      'hotspot_share': sum(frames[k]['hotspots'] for k in ks) / mods if mods else None,
                      'palette_project_flag': sum(frames[k]['palette_project'] for k in ks)}
    summary['per_map'] = per_map
    dist = [frames[k]['best_mean_dist'] for k in pal]
    summary['best_mean_dist_quantiles'] = quantiles(dist)

    comps = components(sub, json.loads(a.pairs.read_text()))
    comps = [c for c in comps if len({k for k, _ in c}) == len(c)]
    mv = defaultdict(lambda: Counter())
    for c in comps:
        rk = {kind[k] for k, _ in c}
        tag = rk.pop() if len(rk) == 1 else 'mixed'
        labels = [sub[k][i]['label'] == 'hotspot' for k, i in c]
        mv[tag]['components'] += 1
        mv[tag]['agree'] += int(all(labels) or not any(labels))
        mv[tag]['any_hotspot'] += int(any(labels))
        mv[tag]['agree_given_any_hotspot'] += int(all(labels))
    summary['multiview'] = {t: dict(v, agree_rate=v['agree'] / v['components'],
                                    hotspot_agree_rate=(v['agree_given_any_hotspot'] / v['any_hotspot']
                                                        if v['any_hotspot'] else None))
                            for t, v in mv.items()}
    (a.out / 'ir_palette.json').write_text(json.dumps({'summary': summary, 'frames': frames}, indent=1),
                                           encoding='utf-8')

    f = lambda v, n=3: '–' if v is None else (f'{v:.{n}f}' if isinstance(v, float) else str(v))
    md = ['### 偽彩色判定', '',
          f"IR 測試影像 {len(frames)} 張；v70 IR 與 v60 IR 完全相同：{same_ir}。",
          '旗標一致性（專案 is_palette, 色度旗標）：' + '，'.join(f'{k}: {v}' for k, v in agree.items()), '',
          '| 畫面 | 張數 | 模組數 | 熱點 | 每張熱點 | 熱點/模組 | 含熱點張數 | 機率中位數 | 熱點機率 p50 | 面板機率 p90 | p>0.5 比例 | logit p50 | corr R-G | corr G-B | corr R-B |',
          '|' + ' --- |' * 15]
    for r, v in by.items():
        md.append(f"| {r} | {v['frames']} | {v['modules']} | {v['hotspots']} | {f(v['hotspots_per_frame'], 2)} | "
                  f"{f(v['hotspot_share_of_modules'])} | {v['frames_with_hotspot']} | "
                  f"{f((v['prob_all'] or {}).get('p50'))} | {f((v['prob_hotspot'] or {}).get('p50'))} | "
                  f"{f((v['prob_panel'] or {}).get('p90'))} | {f(v['share_prob_gt_0.5'])} | "
                  f"{f((v['logit_all'] or {}).get('p50'), 2)} | {f(v['channel_corr_rg_median'])} | "
                  f"{f(v['channel_corr_gb_median'])} | {f(v['channel_corr_rb_median'])} |")
    md += ['', '### 色表最近鄰比對（偽彩色畫面）', '',
           '| 最符合色表 | 張數 | 平均色距中位數 | 色距≤20 像素比例中位數 | 熱點/模組 |', '| --- | --- | --- | --- | --- |']
    for m, v in sorted(per_map.items(), key=lambda kv: -kv[1]['frames']):
        md.append(f"| {m} | {v['frames']} | {f(v['mean_dist_median'], 1)} | {f(v['within20_median'])} | "
                  f"{f(v['hotspot_share'])} |")
    q = summary['best_mean_dist_quantiles'] or {}
    md += ['', f"所有偽彩色畫面最佳色表平均色距：p10 {f(q.get('p10'), 1)}、p50 {f(q.get('p50'), 1)}、"
               f"p90 {f(q.get('p90'), 1)}（RGB 0–255 歐氏距離）。", '',
           '### 多視角一致率（v70，IR 已配準元件）', '',
           '| 元件畫面 | 元件數 | 全體一致 | 一致率 | 含熱點元件 | 含熱點者全為熱點比例 |', '| --- | --- | --- | --- | --- | --- |']
    for t, v in sorted(summary['multiview'].items()):
        md.append(f"| {t} | {v['components']} | {v['agree']} | {f(v['agree_rate'])} | {v['any_hotspot']} | "
                  f"{f(v['hotspot_agree_rate'])} |")
    (a.out / 'ir_palette.md').write_text('\n'.join(md) + '\n', encoding='utf-8')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
