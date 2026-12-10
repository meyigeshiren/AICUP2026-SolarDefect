"""Transfer a donor module's signed heat pattern onto a real host module (Codex round 16, crop space).

All crops are rectified module crops of one size (warp_module). For a donor crop d from frame F,
the reference r_F is the pixelwise median of the rectified normal crops of F (up to --neighbours of them,
chosen at random), and the signed heat pattern is diff = d - r_F (luminance). The host h is a confident
normal module of another frame H. The synthetic crop is
    clip(h + gain * diff, 0, 255),  gain = clip(R_H / max(R_F, 4), 0.67, 1.5)
where R is the P90 - P10 spread of the interior luminance of the frame's normal modules. This keeps the
host's texture and site exposure and adds the donor's heat signature relative to its own neighbours.
Each positive (hotspot donor) has a sham negative made identically from a normal donor on the same host.
Crop names are <frame>_<index>.jpg. Writes the crops and a train_cls.py --extra-index CSV.
"""
import argparse
from collections import defaultdict
import csv
from pathlib import Path
import random

import cv2
import numpy as np


def frame_of(path):
    return Path(path).stem.rsplit('_', 1)[0]


def gray(path):
    image = cv2.imread(str(path))
    if image is None:
        raise RuntimeError(path)
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--donors', type=Path, required=True, help='CSV path column: hotspot crops')
    parser.add_argument('--normals', type=Path, required=True, help='CSV path column: normal crops (sham donors)')
    parser.add_argument('--hosts', type=Path, required=True, help='CSV path column: confident normal host crops')
    parser.add_argument('--context', type=Path, nargs='+', required=True,
                        help='CSV(s) with path and cls (0 = normal) for frame references; hosts count as normal')
    parser.add_argument('--neighbours', type=int, default=5)
    parser.add_argument('--count', type=int, default=600)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    read = lambda p: [r['path'] for r in csv.DictReader(open(p, encoding='utf-8'))]
    donors, normals, hosts = read(args.donors), read(args.normals), read(args.hosts)
    normal_by_frame = defaultdict(list)
    for path in args.context:
        for r in csv.DictReader(open(path, encoding='utf-8')):
            if str(r.get('cls', '0')) == '0':
                normal_by_frame[frame_of(r['path'])].append(r['path'])
    for h in hosts:
        if h not in normal_by_frame[frame_of(h)]:
            normal_by_frame[frame_of(h)].append(h)
    rng = random.Random(args.seed)
    cache = {}

    def reference(frame, exclude):
        if frame not in cache:
            pool = [p for p in normal_by_frame[frame] if p != exclude]
            pick = rng.sample(pool, min(args.neighbours, len(pool))) if pool else []
            stack = np.stack([gray(p) for p in pick]) if pick else None
            if stack is None:
                cache[frame] = None
            else:
                interior = stack[:, 8:-8, 8:-8]
                spread = float(np.percentile(interior, 90) - np.percentile(interior, 10))
                cache[frame] = (np.median(stack, axis=0), spread)
        return cache[frame]

    args.out.mkdir(parents=True, exist_ok=False)
    rows, skipped = [], 0
    n = 0
    while n < args.count and skipped < 50 * args.count:
        host = rng.choice(hosts)
        pair = []
        for cls, pool in ((1, donors), (0, normals)):
            donor = rng.choice(pool)
            if frame_of(donor) == frame_of(host):
                break
            ref_d, ref_h = reference(frame_of(donor), donor), reference(frame_of(host), host)
            if ref_d is None or ref_h is None:
                break
            d, h = gray(donor), gray(host)
            if d.shape != ref_d[0].shape or h.shape != d.shape:
                break
            gain = float(np.clip(ref_h[1] / max(ref_d[1], 4.0), 0.67, 1.5))
            pair.append((cls, np.clip(h + gain * (d - ref_d[0]), 0, 255).astype(np.uint8)))
        if len(pair) != 2:
            skipped += 1
            continue
        for cls, image in pair:
            path = args.out / f'ht{cls}_{n:05d}.jpg'
            cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_GRAY2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
            rows.append({'path': str(path), 'cls': cls})
        n += 1
    with open(args.out / 'index.csv', 'w', newline='') as stream:
        w = csv.DictWriter(stream, fieldnames=['path', 'cls'])
        w.writeheader()
        w.writerows(rows)
    print('pairs', n, 'skipped', skipped, 'frames with reference', len(cache))


if __name__ == '__main__':
    main()
