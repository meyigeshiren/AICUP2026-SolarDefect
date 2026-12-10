"""Relabel the base submission's IR modules with the held-out-validated classifier + dense fusion.

For every IR polygon of --base (hotspot or panel), two scores are computed on the test image:
  classifier  mean anomaly probability of the all-data ConvNeXt checkpoints (logit)
  dense       highest hotspot-class probability of the all-data YOLO detector's raw candidates whose
              box has IoU >= 0.5 with the polygon's bounding box (logit; 0 probability if none)
Each is standardised with the median and IQR of NORMAL modules' out-of-fold scores pooled over the
four held-out groups (from ir_fusion_dense_eval inputs) and averaged; the cut is the F1-optimal one on
those out-of-fold modules under the same standardisation. Classifier scores use one unflipped pass on
JPEG round-tripped crops like fold validation. Zero-area polygons keep their base label. Polygons and EO entries are unchanged. Hotspots that stay hotspots keep their
reasons; new hotspots get the physics-rule sentence with v22's EO crack flags; demoted modules become
panels without a reason.
"""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'src'))
sys.path.insert(0, str(HERE))
GROUPS = ('G01', 'G02', 'G03', 'G04')


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def fold_scores(classifier_dir, dense_dir, arm):
    """Out-of-fold classifier and dense logits with labels, checked like ir_fusion_dense_eval.py."""
    out = []
    for g in GROUPS:
        seeds = [np.load(classifier_dir / g / f'seed{s}' / 'IR_val_latest.npz') for s in range(3)]
        if any((z['frames'] != seeds[0]['frames']).any() or (z['labels'] != seeds[0]['labels']).any() for z in seeds):
            raise ValueError(f'Seed rows differ in {g}')
        y = seeds[0]['labels'] > 0
        rows = json.loads((dense_dir / f'{arm}_{g}.json').read_text())['rows']
        if [r['frame'] for r in rows] != list(seeds[0]['frames']) or np.any(np.array([r['hotspot'] for r in rows]) != y):
            raise ValueError(f'Dense rows and classifier rows disagree in {g}')
        out.append((y, logit(np.mean([1 - z['probabilities'][:, 0] for z in seeds], axis=0)),
                    logit([r['score'] for r in rows])))
    return out


def deployment_rule(folds):
    """Standardise with normals pooled over all four groups (as on test) and pick the F1-optimal cut."""
    stats = {}
    for k, key in ((1, 'cls'), (2, 'dense')):
        pool = np.concatenate([f[k][~f[0]] for f in folds])
        q1, q3 = np.percentile(pool, [25, 75])
        stats[key] = (float(np.median(pool)), float(max(q3 - q1, 1e-6)))
    y = np.concatenate([f[0] for f in folds])
    z = np.concatenate([((f[1] - stats['cls'][0]) / stats['cls'][1] + (f[2] - stats['dense'][0]) / stats['dense'][1]) / 2
                        for f in folds])
    best = None
    for t in np.quantile(z, np.linspace(0.90, 0.9995, 400)):
        tp, fp, fn = int((y & (z >= t)).sum()), int((~y & (z >= t)).sum()), int((y & (z < t)).sum())
        f1 = 2 * tp / max(2 * tp + fp + fn, 1)
        if best is None or f1 > best['f1']:
            best = {'f1': f1, 'threshold': float(t), 'tp': tp, 'fp': fp, 'hotspots': int(y.sum())}
    return stats, best


def classifier_probability(models, image, quads, torch, warp_module, preprocess):
    """One unflipped pass per checkpoint on JPEG round-tripped crops, as in fold validation."""
    crops = []
    for q in quads:
        ok, buffer = cv2.imencode('.jpg', warp_module(image, q, 'IR'))
        if not ok:
            raise RuntimeError('JPEG encoding failed')
        crops.append(preprocess(cv2.imdecode(buffer, cv2.IMREAD_COLOR), 'IR'))
    x = torch.stack(crops)
    probabilities = []
    for m in models:
        with torch.no_grad(), torch.autocast(m.device.type, enabled=m.device.type == 'cuda'):
            p = torch.cat([m.model(x[j:j + 32].to(m.device)).float().softmax(1)[:, 0].cpu()
                           for j in range(0, len(x), 32)]).numpy()
        probabilities.append(1 - p)
    return np.mean(probabilities, axis=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--reason-eo', type=Path, required=True)
    parser.add_argument('--detector', type=Path, required=True, help='all-data no-transplant last.pt')
    parser.add_argument('--classifier', type=Path, action='append', required=True)
    parser.add_argument('--fold-classifier', type=Path, required=True)
    parser.add_argument('--fold-dense', type=Path, required=True)
    parser.add_argument('--fold-arm', default='base')
    parser.add_argument('--matrix', type=Path, required=True)
    parser.add_argument('--test-root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    import torch
    from ultralytics import YOLO
    from ultralytics.data.augment import LetterBox
    from ultralytics.utils.ops import scale_boxes, xywh2xyxy
    from crops import warp_module
    from infer import ModuleClassifier
    from train_cls import preprocess
    from irnorm import ir_to_gray
    from ir_dense_scores import candidate_scores, dense
    from rule_reason_candidate import best_sentences, cause
    from thermal import module_features
    stats, rule = deployment_rule(fold_scores(args.fold_classifier, args.fold_dense, args.fold_arm))
    threshold = rule['threshold']
    print('deployment rule on out-of-fold modules:', rule, stats)
    base = json.loads(args.base.read_text(encoding='utf-8'))
    reason_eo = json.loads(args.reason_eo.read_text(encoding='utf-8'))
    sentences = best_sentences(json.loads(args.matrix.read_text(encoding='utf-8'))['matrix'])
    yolo = YOLO(str(args.detector))
    if dict(yolo.names) != {0: 'solar_panel', 1: 'hotspot'}:
        raise ValueError(f'Unexpected detector classes {yolo.names}')
    net = yolo.model.float().eval().cpu()  # candidate_scores works on CPU tensors
    letterbox = LetterBox((960, 960), auto=True, stride=32)
    if len(args.classifier) != 3 or len({p.resolve() for p in args.classifier}) != 3:
        parser.error('Pass the three distinct seed checkpoints used by the fold calibration')
    models = [ModuleClassifier(path, 'IR') for path in args.classifier]
    if any(m.frame_relative or m.classes != ['normal', 'hotspot'] for m in models):
        raise ValueError('Classifiers must be absolute binary IR checkpoints')
    counts, scores_out = Counter(), {}
    for key in sorted(k for k in base if '/IR/' in k):
        objects = base[key]
        if not objects:
            continue
        image = cv2.imread(str(args.test_root / key))
        if image is None:
            raise RuntimeError(f'Cannot read {key}')
        polygons = [o['points'] for o in objects]
        boxes, hot = candidate_scores(net, ir_to_gray(image), torch, letterbox, scale_boxes, xywh2xyxy)
        dense_p = []
        for poly in polygons:
            p = np.asarray(poly, float)
            if len(p) == 2:  # two-point rectangle
                p = np.array([p[0], [p[1][0], p[0][1]], p[1], [p[0][0], p[1][1]]])
            dense_p.append(dense(boxes, np.asarray(hot), (*p.min(0), *p.max(0))))
        quads = [np.asarray(poly, float) if len(poly) != 2 else
                 np.array([poly[0], [poly[1][0], poly[0][1]], poly[1], [poly[0][0], poly[1][1]]]) for poly in polygons]
        scorable = np.array([cv2.contourArea(q.astype(np.float32)) > 1 for q in quads])
        counts['unscorable_kept'] += int((~scorable).sum())
        cls_p = np.full(len(quads), 0.5)
        if scorable.any():
            cls_p[scorable] = classifier_probability(models, image, [q.tolist() for q, ok in zip(quads, scorable) if ok],
                                                     torch, warp_module, preprocess)
        z = ((logit(cls_p) - stats['cls'][0]) / stats['cls'][1] + (logit(dense_p) - stats['dense'][0]) / stats['dense'][1]) / 2
        scores_out[key] = [float(v) if ok else None for v, ok in zip(z, scorable)]
        eo = any(o['label'] == 'crack' for o in reason_eo.get(key.replace('/IR/', '/EO/'), []))
        decide = [bool(ok) and v >= threshold for v, ok in zip(z, scorable)]
        promote = [i for i, o in enumerate(objects) if decide[i] and o['label'] != 'hotspot']
        features = module_features(ir_to_gray(image), [quads[i].tolist() for i in promote]) if promote else []
        new = {i: sentences[cause(f[2], f[3], f[4], eo)] for i, f in zip(promote, features)}
        relabelled = []
        for i, o in enumerate(objects):
            if not scorable[i]:
                relabelled.append(o)
            elif decide[i]:
                counts['kept' if o['label'] == 'hotspot' else 'promoted'] += 1
                relabelled.append(o if o['label'] == 'hotspot' else {'label': 'hotspot', 'points': o['points'], 'reason': new[i]})
            else:
                counts['demoted' if o['label'] == 'hotspot' else 'panel'] += 1
                relabelled.append({'label': 'solar_panel', 'points': o['points']})
        base[key] = relabelled
    args.out.write_text(json.dumps(base, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    args.out.with_suffix('.scores.json').write_text(json.dumps({'stats': stats, 'rule': rule,
                                                                'scores': scores_out}))
    print(dict(counts), stats, hashlib.sha256(args.out.read_bytes()).hexdigest())


if __name__ == '__main__':
    main()
