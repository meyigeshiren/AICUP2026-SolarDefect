"""Train a pseudo-colour thermal fault detector on the Tunghai University "Drone" dataset (CC BY 4.0).

Roboflow export v10 (YOLOv8, 480x480, classes '0','1','2','fault'). Only class 'fault' (index 3) is
kept and remapped to a single class; polygon rows are converted to their bounding boxes. Images stay
in colour because the competition's pseudo-colour test frames are colour. The official splits are
kept (train / valid / test). After training, the model is evaluated on the dataset's test split.
"""
import argparse
import os
from pathlib import Path
import shutil

import numpy as np


def convert(source, target):
    (target / 'images').mkdir(parents=True)
    (target / 'labels').mkdir(parents=True)
    kept = boxes = 0
    for image in sorted((source / 'images').glob('*')):
        label = source / 'labels' / f'{image.stem}.txt'
        lines = []
        if label.exists():
            for row in label.read_text().splitlines():
                values = row.split()
                if not values or values[0] != '3':
                    continue
                coords = np.array(values[1:], float)
                if len(coords) == 4:
                    x, y, w, h = coords
                else:
                    points = coords.reshape(-1, 2)
                    (x0, y0), (x1, y1) = points.min(0), points.max(0)
                    x, y, w, h = (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0
                if w > 0 and h > 0:
                    lines.append(f'0 {x:.6f} {y:.6f} {w:.6f} {h:.6f}')
        os.link(image, target / 'images' / image.name) if image.stat().st_dev == target.stat().st_dev \
            else shutil.copy2(image, target / 'images' / image.name)
        (target / 'labels' / f'{image.stem}.txt').write_text('\n'.join(lines))
        kept += 1
        boxes += len(lines)
    return kept, boxes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True, help='extracted Roboflow export')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--model', default='yolo11m.pt')
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--epochs', type=int, default=40)
    parser.add_argument('--batch', type=int, default=16)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    data = args.out / 'data'
    for split in ('train', 'valid', 'test'):
        print(split, convert(args.source / split, data / split), flush=True)
    (data / 'fault.yaml').write_text(f'path: {data.as_posix()}\ntrain: train/images\nval: valid/images\n'
                                     f'test: test/images\nnames:\n  0: fault\n')
    from ultralytics import YOLO
    model = YOLO(args.model)
    model.train(data=str(data / 'fault.yaml'), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch, device=0,
                workers=8, seed=42, patience=0, plots=False, project=str(args.out / 'training'), name='fault')
    metrics = YOLO(str(args.out / 'training/fault/weights/last.pt')).val(
        data=str(data / 'fault.yaml'), split='test', imgsz=args.imgsz, batch=args.batch, device=0, plots=False)
    (args.out / 'test_metrics.txt').write_text(str(metrics.results_dict))
    print(metrics.results_dict)


if __name__ == '__main__':
    main()
