"""Relabel IR modules on pseudo-colour test frames with the Tunghai fault detector.

Calibration: on the external palette site (marcos dataset_2, 17 frames, 64 defected modules) the
module score is the highest fault confidence among boxes centred inside the module; the threshold is
the score of the (k+1)-th highest normal module, i.e. at most k false calls there (--false-calls).
Test: on frames that the foreground saturation test marks as pseudo-colour, every IR polygon of the
base becomes hotspot when its score exceeds the threshold and panel otherwise. Gray frames, EO and all
polygons are unchanged. Kept hotspots keep their reasons; new hotspots get the physics-rule sentence
(v22 EO crack flags); demoted modules lose their reason. Zero-area polygons keep their base label.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'src'))
sys.path.insert(0, str(HERE))


def module_scores(model, image, polygons, imgsz):
    result = model.predict(image, imgsz=imgsz, conf=0.01, verbose=False)[0]
    boxes = result.boxes.xyxy.cpu().numpy()
    confidence = result.boxes.conf.cpu().numpy()
    centres = np.stack([(boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2], 1) if len(boxes) else np.zeros((0, 2))
    scores = []
    for polygon in polygons:
        p = np.asarray(polygon, np.float32)
        inside = [cv2.pointPolygonTest(p, (float(x), float(y)), False) >= 0 for x, y in centres]
        scores.append(float(confidence[inside].max()) if any(inside) else 0.0)
    return np.array(scores)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--external', type=Path, required=True, help='marcos thermography directory')
    parser.add_argument('--false-calls', type=int, default=5)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--reason-eo', type=Path, required=True)
    parser.add_argument('--matrix', type=Path, required=True)
    parser.add_argument('--test-root', type=Path, required=True)
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--no-promote', action='store_true',
                        help='only demote base hotspots the detector does not support; never add hotspots')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() or args.out.with_suffix('.scores.json').exists():
        raise FileExistsError(args.out)
    from ultralytics import YOLO
    from irnorm import ir_to_gray
    from ir_promote import is_palette
    from rule_reason_candidate import best_sentences, cause
    from thermal import module_features
    model = YOLO(str(args.weights))
    scores, labels = [], []
    for annotation in sorted((args.external / 'dataset_2/annotations').glob('*.json')):
        items = json.loads(annotation.read_text())['instances']
        image = cv2.imread(str(args.external / 'dataset_2/images' / f'{annotation.stem}.jpg'))
        if image is None:
            raise RuntimeError(f'Cannot read calibration image {annotation.stem}')
        scores.extend(module_scores(model, image, [[[c['x'], c['y']] for c in i['corners']] for i in items], args.imgsz))
        labels.extend(bool(i['defected_module']) for i in items)
    scores, labels = np.array(scores), np.array(labels)
    normal = np.sort(scores[~labels])[::-1]
    if not 0 <= args.false_calls < len(normal):
        parser.error(f'--false-calls must be in [0, {len(normal) - 1}]')
    threshold = float(normal[args.false_calls])
    calibration = {'threshold': threshold, 'false_calls': int((~labels & (scores > threshold)).sum()),
                   'found': int((labels & (scores > threshold)).sum()), 'defects': int(labels.sum())}
    print('calibration', calibration, flush=True)
    base = json.loads(args.base.read_text(encoding='utf-8'))
    reason_eo = json.loads(args.reason_eo.read_text(encoding='utf-8'))
    sentences = best_sentences(json.loads(args.matrix.read_text(encoding='utf-8'))['matrix'])
    counts, saved = Counter(), {}
    for key in sorted(k for k in base if '/IR/' in k):
        image = cv2.imread(str(args.test_root / key))
        if image is None:
            raise RuntimeError(f'Cannot read {key}')
        if not base[key] or not is_palette(image):
            continue
        objects = base[key]
        polygons = [np.asarray(o['points'], float) for o in objects]
        polygons = [np.array([p[0], [p[1][0], p[0][1]], p[1], [p[0][0], p[1][1]]]) if len(p) == 2 else p
                    for p in polygons]  # two-point rectangles
        valid = [len(p) >= 3 and cv2.contourArea(p.astype(np.float32)) > 1 for p in polygons]
        s = module_scores(model, image, [p.tolist() for p in polygons], args.imgsz)
        saved[key] = [float(v) if ok else None for v, ok in zip(s, valid)]
        eo = any(o['label'] == 'crack' for o in reason_eo.get(key.replace('/IR/', '/EO/'), []))
        promote = [] if args.no_promote else [i for i, o in enumerate(objects)
                                              if valid[i] and s[i] > threshold and o['label'] != 'hotspot']
        features = module_features(ir_to_gray(image), [polygons[i].tolist() for i in promote]) if promote else []
        new = {i: sentences[cause(f[2], f[3], f[4], eo)] for i, f in zip(promote, features)}
        result = []
        for i, o in enumerate(objects):
            if not valid[i]:
                result.append(o)
                counts['unscorable_kept'] += 1
            elif s[i] > threshold and (o['label'] == 'hotspot' or not args.no_promote):
                counts['kept' if o['label'] == 'hotspot' else 'promoted'] += 1
                result.append(o if o['label'] == 'hotspot' else {'label': 'hotspot', 'points': o['points'], 'reason': new[i]})
            else:
                counts['demoted' if o['label'] == 'hotspot' else 'panel'] += 1
                result.append({'label': 'solar_panel', 'points': o['points']})
        base[key] = result
        counts['palette_frames'] += 1
    with open(args.out, 'x', encoding='utf-8') as stream:
        stream.write(json.dumps(base, ensure_ascii=False, allow_nan=False))
    with open(args.out.with_suffix('.scores.json'), 'x', encoding='utf-8') as stream:
        stream.write(json.dumps({'calibration': calibration, 'scores': saved}))
    print(dict(counts), hashlib.sha256(args.out.read_bytes()).hexdigest())


if __name__ == '__main__':
    main()
