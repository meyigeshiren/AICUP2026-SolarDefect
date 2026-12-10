"""Phase 1, diagnostic 3: unsupervised clustering of the test frames into "virtual sites" (no training).

IR and EO frames are clustered separately on three equally weighted feature blocks:
  1. 16-bin per-channel colour histograms of the foreground (pixels with max channel > 8);
  2. resolution (log width, log height);
  3. a frozen ImageNet-22k ConvNeXt-Small embedding (timm `convnext_small.fb_in22k_ft_in1k`, global
     average pool, inference only, local Hugging Face cache, CPU), reduced by PCA to 16 dimensions.
Each block is z-scored and divided by sqrt(its dimension). K-Means (k chosen by silhouette over 3..10,
n_init 10) and HDBSCAN (min_cluster_size 8) are run with random_state = 0.
Per K-Means cluster: frames, gray/pseudo-colour share, v70 hotspot and crack shares, v60/v70 classifier
probability quantiles (IR) and the matched EO detector confidence quantiles (EO, from a saved raw test
output), median module short side. Clusters with extreme hotspot shares or saturated probabilities are
flagged. The assignment is saved for `scripts/verify_submission_guard.py`.
"""
import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from diag_common import ROOT  # noqa: E402
from evaluate import match, to_poly  # noqa: E402
from ir_promote import is_palette  # noqa: E402

SEED = 0
BACKBONE = 'convnext_small.fb_in22k_ft_in1k'
INPUT = {'IR': (320, 256), 'EO': (448, 256)}  # (w, h) fed to the frozen backbone


def colour_hist(image):
    fg = image.max(axis=2) > 8
    px = image[fg] if fg.any() else image.reshape(-1, 3)
    return np.concatenate([np.histogram(px[:, c], bins=16, range=(0, 256))[0] / len(px) for c in range(3)])


def embed(images, mod, threads):
    import torch
    import timm
    torch.manual_seed(SEED)
    torch.set_num_threads(threads)
    model = timm.create_model(BACKBONE, pretrained=True, num_classes=0).eval()
    mean = np.array([0.485, 0.456, 0.406], np.float32)
    std = np.array([0.229, 0.224, 0.225], np.float32)
    feats = []
    with torch.no_grad():
        for i in range(0, len(images), 16):
            batch = [(cv2.resize(im, INPUT[mod], interpolation=cv2.INTER_AREA)[..., ::-1] / 255.0 - mean) / std
                     for im in images[i:i + 16]]
            x = torch.from_numpy(np.stack(batch).transpose(0, 3, 1, 2).astype(np.float32))
            feats.append(model(x).numpy())
    return np.concatenate(feats)


def block(x):
    x = np.asarray(x, np.float64)
    sd = x.std(axis=0)
    sd[sd == 0] = 1
    return (x - x.mean(axis=0)) / sd / np.sqrt(x.shape[1])


def short_side(points):
    if len(points) < 3:
        (x1, y1), (x2, y2) = points
        return min(abs(x2 - x1), abs(y2 - y1))
    (_, _), (w, h), _ = cv2.minAreaRect(np.float32(points))
    return min(w, h)


def q(v, ps=(10, 50, 90)):
    if not len(v):
        return {}
    return {f'p{p}': float(np.percentile(v, p)) for p in ps}


def cluster(features):
    from sklearn.cluster import HDBSCAN, KMeans
    from sklearn.metrics import silhouette_score
    best = None
    for k in range(3, 11):
        km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(features)
        s = silhouette_score(features, km.labels_, random_state=SEED)
        if best is None or s > best[0]:
            best = (s, k, km.labels_)
    hd = HDBSCAN(min_cluster_size=8).fit(features).labels_
    return best, hd


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--test-root', type=Path, default=ROOT / 'data' / '9_30_test_set')
    ap.add_argument('--sub', type=Path, required=True, help='v70 submission')
    ap.add_argument('--scores', type=Path, required=True, help='v60 *.scores.json (v70 IR = v60 IR)')
    ap.add_argument('--eo-raw', type=Path, required=True, help='saved EO detector raw test output with scores')
    ap.add_argument('--threads', type=int, default=3)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    os.environ.setdefault('HF_HUB_OFFLINE', '1')
    a.out.mkdir(parents=True, exist_ok=True)
    sub = json.loads(a.sub.read_text(encoding='utf-8'))
    scores = json.loads(a.scores.read_text())
    for key, per in scores.items():  # v70 IR = v60 IR is checked in diag_ir_palette; guard indices here
        assert all(int(i) < len(sub[key]) for i in per), key
    eo_raw = json.loads(a.eo_raw.read_text(encoding='utf-8'))
    result, md, assign, sizes = {}, [], {}, {}
    palette = {}
    for mod in ['IR', 'EO']:
        keys = sorted(k for k in sub if f'/{mod}/' in k)
        images = []
        for k in keys:
            im = cv2.imread(str(a.test_root / k))
            if im is None:
                raise RuntimeError(k)
            images.append(im)
            sizes[k] = [int(im.shape[1]), int(im.shape[0])]
            if mod == 'IR':
                palette[k.rsplit('/', 1)[-1]] = bool(is_palette(im))
        hist = np.stack([colour_hist(im) for im in images])
        res = np.array([[np.log(im.shape[1]), np.log(im.shape[0])] for im in images])
        emb = embed(images, mod, a.threads)
        from sklearn.decomposition import PCA
        emb16 = PCA(n_components=16, random_state=SEED).fit_transform(emb)
        feats = np.hstack([block(hist), block(res), block(emb16)])
        (sil, k, labels), hd = cluster(feats)
        assign[mod] = {key: int(c) for key, c in zip(keys, labels)}
        stats = {}
        g_mod = g_anom = 0
        for key in keys:
            g_mod += len(sub[key])
            g_anom += sum(o['label'] in ('hotspot', 'crack') for o in sub[key])
        global_share = g_anom / g_mod
        all_probs = [s for key in keys for s in scores.get(key, {}).values()] if mod == 'IR' else []
        global_hi = float(np.mean(np.asarray(all_probs) > 0.5)) if all_probs else None
        for c in sorted(set(labels)):
            ks = [key for key, l in zip(keys, labels) if l == c]
            mods = sum(len(sub[key]) for key in ks)
            anom_label = 'hotspot' if mod == 'IR' else 'crack'
            anom = sum(o['label'] == anom_label for key in ks for o in sub[key])
            sides = [short_side(o['points']) for key in ks for o in sub[key]]
            name = lambda key: key.rsplit('/', 1)[-1]
            row = {
                'frames': len(ks), 'modules': mods, anom_label: anom,
                f'{anom_label}_share': anom / mods if mods else None,
                'frames_with_anomaly': sum(any(o['label'] == anom_label for o in sub[key]) for key in ks),
                'palette_share': float(np.mean([palette[name(key)] for key in ks])),
                'size_mode': Counter(tuple(sizes[key]) for key in ks).most_common(1)[0][0],
                'module_short_side': q(sides),
                'hdbscan_labels': dict(Counter(int(h) for key, h, l in zip(keys, hd, labels) if l == c)),
            }
            if mod == 'IR':
                probs = [s for key in ks for s in scores.get(key, {}).values()]
                hot_p = [s for key in ks for i, s in scores.get(key, {}).items()
                         if sub[key][int(i)]['label'] == 'hotspot']
                row.update(prob=q(probs, (50, 90, 99)), prob_hotspot=q(hot_p, (10, 50, 90)),
                           share_prob_gt_05=float(np.mean(np.asarray(probs) > 0.5)) if probs else None)
            else:
                conf_crack, conf_panel = [], []
                n_crack = n_panel = 0
                for key in ks:
                    for label, bucket in (('crack', conf_crack), ('solar_panel', conf_panel)):
                        mine = [o for o in sub[key] if o['label'] == label]
                        raw = [o for o in eo_raw.get(key, []) if o['label'] == label]
                        # one-to-one, same class, IoU >= 0.5 (evaluate.match)
                        for i, j in match([to_poly(o['points']) for o in mine], [to_poly(o['points']) for o in raw]):
                            bucket.append(raw[j]['score'])
                        if label == 'crack':
                            n_crack += len(mine)
                        else:
                            n_panel += len(mine)
                ir_keys = [key.replace('/EO/', '/IR/') for key in ks]
                ir_mod = sum(len(sub[x]) for x in ir_keys)
                row.update(conf_crack=q(conf_crack), conf_panel=q(conf_panel, (10, 50)),
                           conf_crack_matched=f'{len(conf_crack)}/{n_crack}',
                           conf_panel_matched=f'{len(conf_panel)}/{n_panel}',
                           paired_ir_hotspot_share=(sum(o['label'] == 'hotspot' for x in ir_keys for o in sub[x])
                                                    / ir_mod if ir_mod else None))
            share = row[f'{anom_label}_share'] or 0.0
            flags = []
            if mods >= 200 and share > 3 * global_share:
                flags.append('anomaly share > 3x global')
            if mods >= 200 and share < global_share / 3:
                flags.append('anomaly share < 1/3 global')
            if mod == 'IR' and row['share_prob_gt_05'] is not None and global_hi and \
                    row['share_prob_gt_05'] > 3 * global_hi:
                flags.append('probability saturation (p>0.5 share > 3x global): self-training collapse suspect')
            if mod == 'IR' and row['prob'] and row['prob']['p50'] > 0.3:
                flags.append('median module probability > 0.3: self-training collapse suspect')
            row['flags'] = flags
            stats[int(c)] = row
        result[mod] = {'k': int(k), 'silhouette': float(sil), 'global_anomaly_share': global_share,
                       'global_share_prob_gt_05': global_hi,
                       'hdbscan_clusters': int(len(set(hd)) - (1 if -1 in hd else 0)),
                       'hdbscan_noise': int((hd == -1).sum()), 'clusters': stats}
        f = lambda v, n=3: '–' if v is None else (f'{v:.{n}f}' if isinstance(v, float) else str(v))
        anom = 'hotspot' if mod == 'IR' else 'crack'
        md += [f'### {mod}：K-Means k={k}（silhouette {sil:.3f}）；HDBSCAN {result[mod]["hdbscan_clusters"]} 群、'
               f'雜訊 {result[mod]["hdbscan_noise"]} 張；全體{anom}比例 {global_share:.4f}', '']
        if mod == 'IR':
            md += ['| 群 | 張數 | 偽彩色比例 | 尺寸眾數 | 模組 | 熱點 | 熱點比例 | 含熱點張數 | 機率 p50/p90/p99 | '
                   'p>0.5 比例 | 熱點機率 p10/p50 | 模組短邊 p50 | HDBSCAN 標籤 | 警示 |', '|' + ' --- |' * 14]
            for c, r in stats.items():
                md.append(f"| {c} | {r['frames']} | {f(r['palette_share'], 2)} | {r['size_mode'][0]}×{r['size_mode'][1]} | "
                          f"{r['modules']} | {r['hotspot']} | {f(r['hotspot_share'], 4)} | {r['frames_with_anomaly']} | "
                          f"{f(r['prob'].get('p50'))}/{f(r['prob'].get('p90'))}/{f(r['prob'].get('p99'))} | "
                          f"{f(r['share_prob_gt_05'], 4)} | {f(r['prob_hotspot'].get('p10'))}/{f(r['prob_hotspot'].get('p50'))} | "
                          f"{f(r['module_short_side'].get('p50'), 1)} | {r['hdbscan_labels']} | {'；'.join(r['flags']) or '–'} |")
        else:
            md += ['| 群 | 張數 | 對應 IR 偽彩色比例 | 尺寸眾數 | 模組 | 裂痕 | 裂痕比例 | 含裂痕張數 | 裂痕信心 p10/p50/p90 | '
                   '面板信心 p10/p50 | 對應 IR 熱點比例 | 模組短邊 p50 | HDBSCAN 標籤 | 警示 |', '|' + ' --- |' * 14]
            for c, r in stats.items():
                cc = r['conf_crack']
                md.append(f"| {c} | {r['frames']} | {f(r['palette_share'], 2)} | {r['size_mode'][0]}×{r['size_mode'][1]} | "
                          f"{r['modules']} | {r['crack']} | {f(r['crack_share'], 4)} | {r['frames_with_anomaly']} | "
                          f"{f(cc.get('p10'))}/{f(cc.get('p50'))}/{f(cc.get('p90'))}（{r['conf_crack_matched']}）| "
                          f"{f(r['conf_panel'].get('p10'))}/{f(r['conf_panel'].get('p50'))} | "
                          f"{f(r['paired_ir_hotspot_share'], 4)} | {f(r['module_short_side'].get('p50'), 1)} | "
                          f"{r['hdbscan_labels']} | {'；'.join(r['flags']) or '–'} |")
        md.append('')
    import timm
    import torch
    import sklearn
    payload = {'versions': {'timm': timm.__version__, 'torch': torch.__version__, 'sklearn': sklearn.__version__,
                            'opencv': cv2.__version__},
               'method': f'KMeans silhouette-selected, seed {SEED}, {BACKBONE} + colour hist + size',
               'assign': assign, 'sizes': sizes, 'palette': palette, 'summary': result}
    (a.out / 'test_clusters.json').write_text(json.dumps(payload, indent=1, default=list), encoding='utf-8')
    (a.out / 'test_clusters.md').write_text('\n'.join(md) + '\n', encoding='utf-8')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
