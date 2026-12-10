"""Add survey-scale "zoom-out" mosaics to a prepared YOLO segmentation training set.

For each source training frame whose median module short edge m exceeds the target band, draw a
target t log-uniformly in [--min-target, --max-target], set s = t / m, and choose an n x n grid
(n = clip(round(1 / s), 2, 3)). The source and n*n - 1 other random training frames are area-resized
into the grid cells (aspect preserved, centred on a black cell), so modules shrink to survey scale.
Mild Gaussian blur and noise are applied at the reduced scale and the mosaic is saved as JPEG Q95.
Polygons are transformed with the same scale and offset; original frames are untouched.
"""
import argparse
import json
import math
import random
from pathlib import Path

import cv2
import numpy as np


def read_labels(path):
    rows = []
    for line in path.read_text().splitlines():
        values = line.split()
        if len(values) >= 7:
            rows.append((int(values[0]), np.array(values[1:], float).reshape(-1, 2)))
    return rows


def short_edge(points, width, height):
    p = points * [width, height]
    return min(np.linalg.norm(p[i] - p[(i + 1) % len(p)]) for i in range(len(p)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train-dir', type=Path, required=True, help='YOLO split directory with images/ and labels/')
    parser.add_argument('--min-target', type=float, required=True)
    parser.add_argument('--max-target', type=float, required=True)
    parser.add_argument('--copies', type=int, default=1, help='mosaics generated per eligible source frame')
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    rng = random.Random(args.seed)
    nprng = np.random.default_rng(args.seed)
    images = sorted(p for p in (args.train_dir / 'images').glob('*.jpg') if not p.stem.startswith('zoom_'))
    info = {}
    for image in images:
        label = args.train_dir / 'labels' / f'{image.stem}.txt'
        if not label.exists():
            continue
        frame = cv2.imread(str(image))
        height, width = frame.shape[:2]
        rows = read_labels(label)
        if rows:
            info[image] = (width, height, rows, float(np.median([short_edge(p, width, height) for _, p in rows])))
    sources = [p for p, v in info.items() if v[3] > args.max_target]
    pool = list(info)
    stats = {'eligible_sources': len(sources), 'mosaics': 0, 'objects': 0}
    for source in sources:
        width, height, _, median = info[source]
        for copy in range(args.copies):
            target = math.exp(rng.uniform(math.log(args.min_target), math.log(args.max_target)))
            n = int(np.clip(round(median / target), 2, 3))  # 4x4 mosaics carry too many masks for 16 GB
            canvas = np.zeros((height, width, 3), np.uint8)
            cell_w, cell_h = width // n, height // n
            members = [source] + rng.sample([p for p in pool if p != source], n * n - 1)
            rng.shuffle(members)
            lines = []
            for index, member in enumerate(members):
                mw, mh, rows, _ = info[member]
                scale = min(cell_w / mw, cell_h / mh)
                rw, rh = max(1, int(mw * scale)), max(1, int(mh * scale))
                tile = cv2.resize(cv2.imread(str(member)), (rw, rh), interpolation=cv2.INTER_AREA)
                ox = (index % n) * cell_w + (cell_w - rw) // 2
                oy = (index // n) * cell_h + (cell_h - rh) // 2
                canvas[oy:oy + rh, ox:ox + rw] = tile
                for cls, points in rows:
                    p = points * [rw, rh] + [ox, oy]
                    coords = ' '.join(f'{x / width:.6f} {y / height:.6f}' for x, y in p)
                    lines.append(f'{cls} {coords}')
            sigma = rng.uniform(0.3, 0.8)
            canvas = cv2.GaussianBlur(canvas, (0, 0), sigma)
            noise = nprng.normal(0, rng.uniform(1.0, 3.0), canvas.shape)
            canvas = np.clip(canvas.astype(np.float32) + noise, 0, 255).astype(np.uint8)
            name = f'zoom_{source.stem}_{copy}'
            cv2.imwrite(str(args.train_dir / 'images' / f'{name}.jpg'), canvas, [cv2.IMWRITE_JPEG_QUALITY, 95])
            (args.train_dir / 'labels' / f'{name}.txt').write_text('\n'.join(lines))
            stats['mosaics'] += 1
            stats['objects'] += len(lines)
    (args.train_dir.parent / f'zoom_out_{args.train_dir.name}.json').write_text(json.dumps(stats, indent=2))
    print(stats)


if __name__ == '__main__':
    main()
