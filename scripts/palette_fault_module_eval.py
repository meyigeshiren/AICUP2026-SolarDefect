"""Score annotated modules of the external thermography set with the Tunghai fault detector.

Module score = highest fault confidence among detector boxes whose centre lies inside the module
polygon (0 when none). Frames are fed as stored (colour for the palette site, gray for the other).
Reports AP and defects found at fixed false-call counts, per subset, for comparison with the
palette_dev_check.py results (submitted fusion AP 0.445 on the palette site, 0.122 on the gray site).
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from sklearn.metrics import average_precision_score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True, help='directory with dataset_1 and dataset_2')
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    from ultralytics import YOLO
    model = YOLO(str(args.weights))
    report = {}
    for subset in ('dataset_1', 'dataset_2'):
        scores, labels = [], []
        for annotation in sorted((args.data / subset / 'annotations').glob('*.json')):
            items = json.loads(annotation.read_text())['instances']
            image = cv2.imread(str(args.data / subset / 'images' / f'{annotation.stem}.jpg'))
            result = model.predict(image, imgsz=args.imgsz, conf=0.01, verbose=False)[0]
            boxes = result.boxes.xyxy.cpu().numpy()
            confidence = result.boxes.conf.cpu().numpy()
            centres = np.stack([(boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2], 1) if len(boxes) else np.zeros((0, 2))
            for item in items:
                polygon = np.array([[c['x'], c['y']] for c in item['corners']], np.float32)
                inside = [cv2.pointPolygonTest(polygon, (float(x), float(y)), False) >= 0 for x, y in centres]
                scores.append(float(confidence[inside].max()) if any(inside) else 0.0)
                labels.append(bool(item['defected_module']))
        y, s = np.array(labels), np.array(scores)
        normal = np.sort(s[~y])[::-1]
        found = {}
        for false_calls in (5, 10, 20, 40):
            threshold = normal[false_calls] if false_calls < len(normal) else -1
            found[str(false_calls)] = int((y & (s > threshold)).sum())
        report[subset] = {'modules': int(len(y)), 'defects': int(y.sum()), 'ap': float(average_precision_score(y, s)),
                          'modules_with_any_box': int((s > 0).sum()), 'defects_found_at_false_calls': found}
        print(subset, report[subset], flush=True)
    args.out.write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
