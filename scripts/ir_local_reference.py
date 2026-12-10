"""IR hotspot evidence relative to nearby comparable modules (development experiment).

For each module polygon, the k nearest modules in the same frame with area within [0.5, 2] times
the target are rectified to the same crop; their pixelwise median is the local reference. Residual
features (target minus reference) are appended to the existing thermal features, a balanced
logistic regression is fitted on ground-truth modules of the training groups, and the development
detector polygons are scored. The output replaces the thermal probabilities in the fusion evaluation.
"""
import argparse
import csv
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from crops import warp_module  # noqa: E402
from irnorm import ir_to_gray  # noqa: E402
from prepare_data import GROUPS, TRAIN  # noqa: E402
from thermal import module_features  # noqa: E402

DEV_VAL = {'G01', 'G03', 'G09', 'G12'}


def local_features(gray, polys, k=6):
    if not polys:
        return np.zeros((0, 9), np.float32)
    crops = np.stack([warp_module(gray, q, 'IR')[8:-8, 8:-8, 0].astype(np.float32) for q in polys])
    centers = np.array([np.mean(np.asarray(q, float), axis=0) for q in polys])
    areas = np.array([abs(cv2.contourArea(np.asarray(q, np.float32))) for q in polys]) + 1e-6
    rows = []
    for i in range(len(polys)):
        ratio = areas / areas[i]
        candidates = [j for j in np.argsort(np.linalg.norm(centers - centers[i], axis=1))
                      if j != i and 0.5 <= ratio[j] <= 2.0][:k]
        if len(candidates) < 2:
            rows.append([0.0] * 8 + [len(candidates)])
            continue
        residual = crops[i] - np.median(crops[candidates], axis=0)
        h, w = residual.shape
        cells = [residual[r * h // 3:(r + 1) * h // 3, c * w // 3:(c + 1) * w // 3].mean()
                 for r in range(3) for c in range(3)]
        columns = [residual[:, c * w // 3:(c + 1) * w // 3].mean() for c in range(3)]
        rows_ = [residual[r * h // 3:(r + 1) * h // 3].mean() for r in range(3)]
        rows.append([residual.mean(), np.percentile(residual, 99), np.percentile(residual, 99.9),
                     max(cells), max(columns), max(rows_), (residual > 15).mean(), residual.std(),
                     len(candidates)])
    return np.asarray(rows, np.float32)


def features(image, polys):
    gray = ir_to_gray(image)
    return np.hstack([module_features(gray, polys), local_features(gray, polys)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--geometry', type=Path, required=True, help='validation_raw.json of the development split')
    parser.add_argument('--out', type=Path, required=True, help='probabilities.json for the fusion evaluation')
    parser.add_argument('--no-local', action='store_true', help='control: thermal features only, same fitting')
    args = parser.parse_args()
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    groups = {r['frame_id']: r['group'] for r in csv.DictReader(open(GROUPS))}
    X, y = [], []
    for label in sorted((TRAIN / 'IR/label').glob('*.json')):
        if groups[label.stem] in DEV_VAL:
            continue
        shapes = json.loads(label.read_text(encoding='utf-8'))['shapes']
        image = cv2.imread(str(TRAIN / 'IR/image' / f'{label.stem}.jpg'))
        X.append(features(image, [s['points'] for s in shapes]))
        y.extend(s['label'] == 'hotspot' for s in shapes)
    X, y = np.vstack(X), np.asarray(y)
    if args.no_local:
        X = X[:, :14]
    model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000, class_weight='balanced'))
    model.fit(X, y)
    raw = json.loads(args.geometry.read_text())
    scores = {}
    for key, objects in raw.items():
        polys = [o['points'] for o in objects]
        if not polys:
            scores[key] = []
            continue
        image = cv2.imread(str(TRAIN / 'IR/image' / Path(key).name))
        F = features(image, polys)
        scores[key] = model.predict_proba(F[:, :14] if args.no_local else F)[:, 1].tolist()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(scores))
    print('train modules', len(y), 'hotspots', int(y.sum()))


if __name__ == '__main__':
    main()
