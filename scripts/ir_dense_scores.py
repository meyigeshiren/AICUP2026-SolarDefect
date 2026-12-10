"""Hotspot ranking of held-out IR modules from the detector's class scores before argmax and NMS.

For every annotated module of the held-out group, the dense score is the highest hotspot-class
probability among raw detector candidates whose box has IoU >= 0.5 with the module's bounding box
(0 when there is none, which counts as not found). Recall uses a threshold picked on the same held-out
normals, so it is a within-fold ranking diagnostic, not a calibrated operating point. Unmatched and
duplicate detector calls are not counted.
CPU only. The checkpoint must come from a run whose validation group is exactly --group.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import sys

import cv2  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))


def candidate_scores(net, gray_bgr, torch, letterbox, scale_boxes, xywh2xyxy):
    """Boxes (xyxy, original pixels) and hotspot probabilities of all raw candidates."""
    height, width = gray_bgr.shape[:2]
    padded = letterbox(image=gray_bgr)
    tensor = torch.from_numpy(padded[:, :, ::-1].transpose(2, 0, 1).copy()).float()[None] / 255
    with torch.no_grad():
        output = net(tensor)
    while isinstance(output, (list, tuple)):
        output = output[0]
    prediction = output[0].numpy()  # 4 + classes + mask coefficients, candidates
    boxes = scale_boxes(padded.shape[:2], xywh2xyxy(output[0][:4].T), (height, width)).numpy()  # clips to the image
    return boxes, prediction[5]


def dense(boxes, scores, module):
    x0, y0, x1, y1 = module
    iw = np.clip(np.minimum(boxes[:, 2], x1) - np.maximum(boxes[:, 0], x0), 0, None)
    ih = np.clip(np.minimum(boxes[:, 3], y1) - np.maximum(boxes[:, 1], y0), 0, None)
    inter = iw * ih
    area = np.clip(boxes[:, 2] - boxes[:, 0], 0, None) * np.clip(boxes[:, 3] - boxes[:, 1], 0, None)
    overlap = inter / np.maximum(area + (x1 - x0) * (y1 - y0) - inter, 1e-6)
    hit = overlap >= 0.5
    return float(scores[hit].max()) if hit.any() else 0.0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True, help='lab_ir_detector.py output directory')
    parser.add_argument('--group', required=True)
    parser.add_argument('--imgsz', type=int, default=960)
    parser.add_argument('--epochs', type=int, default=60)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = ''  # standalone runs stay on CPU; importers keep CUDA
    split = json.loads((args.run / 'data/split_manifest.json').read_text(encoding='utf-8'))
    if split['val_groups'] != [args.group] or args.group in split['train_groups']:
        raise ValueError(f"{args.run} does not hold out exactly {args.group}: {split['val_groups']}")
    epochs = [row for row in csv.reader(open(args.run / 'training/IR/results.csv'))][1:]
    if not (args.run / 'results.json').exists() or int(epochs[-1][0]) != args.epochs:
        raise ValueError(f'{args.run} is not a completed {args.epochs}-epoch run')
    if args.out.exists():
        raise FileExistsError(args.out)
    import torch
    from sklearn.metrics import average_precision_score
    from ultralytics import YOLO
    from ultralytics.data.augment import LetterBox
    from ultralytics.utils.ops import scale_boxes, xywh2xyxy
    from irnorm import ir_to_gray
    from prepare_data import GROUPS, TRAIN
    from rootcause import categorize
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)
    yolo = YOLO(str(args.run / 'training/IR/weights/last.pt'))
    if dict(yolo.names) != {0: 'solar_panel', 1: 'hotspot'}:
        raise ValueError(f'Unexpected classes {yolo.names}')
    net = yolo.model.float().eval()
    letterbox = LetterBox((args.imgsz, args.imgsz), auto=True, stride=32)
    frames = sorted(split['frames']['val'])
    if frames != sorted(r['frame_id'] for r in csv.DictReader(open(GROUPS)) if r['group'] == args.group)             or set(frames) & set(split['frames']['train']):
        raise ValueError('Held-out frames disagree with the manifest')
    rows = []
    for frame in frames:
        shapes = json.loads((TRAIN / 'IR/label' / f'{frame}.json').read_text(encoding='utf-8'))['shapes']
        image = cv2.imread(str(TRAIN / 'IR/image' / f'{frame}.jpg'))
        if image is None:
            raise RuntimeError(f'Cannot read {frame}')
        boxes, scores = candidate_scores(net, ir_to_gray(image), torch, letterbox, scale_boxes, xywh2xyxy)
        for i, shape in enumerate(shapes):
            p = np.asarray(shape['points'], float)
            hot = shape['label'] == 'hotspot'
            rows.append({'frame': frame, 'index': i, 'hotspot': hot,
                         'cause': categorize('hotspot', shape['reason']) if hot else 'normal',
                         'score': dense(boxes, scores, (*p.min(0), *p.max(0)))})
    y = np.array([r['hotspot'] for r in rows])
    s = np.array([r['score'] for r in rows])
    normal = np.sort(s[~y])[::-1]
    report = {'run': str(args.run), 'group': args.group, 'modules': len(rows), 'hotspots': int(y.sum()),
              'ap': float(average_precision_score(y, s)) if y.any() else None, 'chance_ap': float(y.mean()),
              'without_candidate': int((s == 0).sum()), 'recall_at_false_calls_per_1000': {}}
    for rate in (1.25, 5, 10):
        allowed = int(rate * len(normal) / 1000)
        threshold = normal[allowed] if allowed < len(normal) else -np.inf
        found = y & (s > threshold)
        report['recall_at_false_calls_per_1000'][str(rate)] = {
            'allowed': allowed, 'false_calls': int((~y & (s > threshold)).sum()), 'found': int(found.sum())}
    report['rows'] = rows
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report))
    print({k: v for k, v in report.items() if k != 'rows'})


if __name__ == '__main__':
    main()
