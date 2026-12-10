"""Check IR hotspot scoring on an external annotated set with gray and pseudo-colour frames.

Uses the marcosgabriel/photovoltaic-system-thermography Kaggle dataset (CC0): module corners with a
defected_module flag. Scores every annotated module with the submitted fusion (ConvNeXt + thermal,
frozen calibration) under two pseudo-colour conversions:
  luminance  current ir_to_gray behaviour
  inferno    nearest-entry inverse of the OpenCV INFERNO colormap (index 0-255 as gray)
Gray frames are identical under both. Reports per subset: AP, alarms at the frozen threshold, recall.
"""
import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))


def inferno_index(image):
    lut = cv2.applyColorMap(np.arange(256, dtype=np.uint8).reshape(-1, 1), cv2.COLORMAP_INFERNO).reshape(-1, 3)
    pixels = image.reshape(-1, 3).astype(np.int32)
    # Exact nearest neighbour over 256 entries via unique colours keeps memory small.
    colours, inverse = np.unique(pixels, axis=0, return_inverse=True)
    distance = ((colours[:, None, :] - lut[None].astype(np.int32)) ** 2).sum(-1)
    index = distance.argmin(1).astype(np.uint8)[inverse.ravel()].reshape(image.shape[:2])
    return cv2.cvtColor(index, cv2.COLOR_GRAY2BGR)


def logits(p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True, help='directory with dataset_1 and dataset_2')
    parser.add_argument('--inputs', type=Path, required=True, help='IR_all.pt, thermal.joblib, calibration.json')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    import joblib
    from infer import ModuleClassifier
    from irnorm import ir_to_gray
    from thermal import module_features
    classifier = ModuleClassifier(args.inputs / 'IR_all.pt', 'IR')
    thermal = joblib.load(args.inputs / 'thermal.joblib')
    calibration = json.loads((args.inputs / 'calibration.json').read_text())
    center, scale = np.asarray(calibration['center']), np.asarray(calibration['scale'])
    report = {}
    for subset in ('dataset_1', 'dataset_2'):
        for conversion in ('luminance', 'inferno'):
            scores, labels = [], []
            for annotation in sorted((args.data / subset / 'annotations').glob('*.json')):
                items = json.loads(annotation.read_text())['instances']
                image = cv2.imread(str(args.data / subset / 'images' / f'{annotation.stem}.jpg'))
                colour = float(cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[..., 1].mean()) > 40
                if colour and conversion == 'inferno':
                    image = inferno_index(image)
                polygons = [[[c['x'], c['y']] for c in item['corners']] for item in items]
                neural = np.concatenate([classifier(image, polygons[j:j + 16])[:, 1] for j in range(0, len(polygons), 16)])
                heat = thermal.predict_proba(module_features(ir_to_gray(image), polygons))[:, 1]
                fused = ((logits(np.column_stack((neural, heat))) - center) / scale).mean(axis=1)
                scores.extend(fused.tolist())
                labels.extend(bool(item['defected_module']) for item in items)
            scores, labels = np.asarray(scores), np.asarray(labels)
            alarms = scores >= calibration['threshold']
            report[f'{subset}/{conversion}'] = {
                'modules': int(len(labels)), 'defects': int(labels.sum()),
                'ap': float(average_precision_score(labels, scores)),
                'alarms': int(alarms.sum()), 'true_alarms': int((alarms & labels).sum()),
                'recall': float((alarms & labels).sum() / max(labels.sum(), 1)),
                'alarm_rate': float(alarms.mean()),
                'threshold': calibration['threshold'],
                'scores': scores.tolist(), 'labels': labels.astype(int).tolist()}
            print(subset, conversion, {k: v for k, v in report[f'{subset}/{conversion}'].items()
                                       if k not in ('scores', 'labels')}, flush=True)
    args.out.write_text(json.dumps(report, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
