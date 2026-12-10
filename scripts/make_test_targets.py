"""Write test EO frames with a submission's EO polygons as YOLO-seg pseudo labels (transplant targets).

Each EO frame of --submission becomes images/<stem>.jpg (hard link or copy of the test image) and
labels/<stem>.txt with class 0 for solar_panel and 1 for crack, coordinates normalised by the image size.
Two-point boxes become rectangles. No test answer is used: labels are the submission's own predictions.
The directory serves only as background for crack_transplant.py --target-dir.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from prepare_data import NAMES, yolo_segment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--submission', type=Path, required=True)
    parser.add_argument('--test-root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    (args.out / 'images').mkdir(parents=True, exist_ok=False)
    (args.out / 'labels').mkdir(parents=True)
    sub = json.loads(args.submission.read_text(encoding='utf-8'))
    n = 0
    for key, objects in sorted(sub.items()):
        if '/EO/' not in key or not objects:
            continue
        src = args.test_root / key
        h, w = cv2.imread(str(src)).shape[:2]
        stem = 'test_' + Path(key).stem
        dst = args.out / 'images' / f'{stem}.jpg'
        try:
            os.link(src, dst)
        except OSError:
            shutil.copy2(src, dst)
        lines = []
        for o in objects:
            cls = NAMES['EO'].index(o['label'])
            lines.append(yolo_segment(cls, o['points'], w, h))
        (args.out / 'labels' / f'{stem}.txt').write_text('\n'.join(lines))
        n += 1
    print('frames', n)


if __name__ == '__main__':
    main()
