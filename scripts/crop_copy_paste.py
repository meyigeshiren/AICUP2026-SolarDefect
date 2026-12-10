"""Crop-level hotspot copy-paste for the IR module classifier (Codex round 13, IR item 2).

A synthetic positive takes a real hotspot module crop (donor) and places it in a target frame with the
donor's brightness offset preserved relative to its own frame:
    synthetic = clip(donor - donor_reference + target_reference, 0, 255)       (luminance, all channels)
where each reference is the median interior luminance of the modules of that crop's frame (the same
interior region thermal features use). The target is a confident normal module of another frame; its
frame reference moves the donor's whole-module heat signature onto the target site's exposure. An equal
number of sham negatives applies the same shift to a normal donor (normal-to-normal), so brightness alone
does not identify the class. Crop file names are <frame>_<index>.jpg; the frame id is the part before
the last underscore. Writes the crops and a train_cls.py --extra-index CSV (path, cls).
"""
import argparse
from collections import defaultdict
import csv
from pathlib import Path
import random
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))


def frame_of(path):
    return Path(path).stem.rsplit('_', 1)[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--donors', type=Path, required=True, help='CSV path column: hotspot crops')
    parser.add_argument('--normals', type=Path, required=True, help='CSV path column: normal crops for sham donors')
    parser.add_argument('--targets', type=Path, required=True, help='CSV path column: confident normal target crops')
    parser.add_argument('--context', type=Path, nargs='+', required=True,
                        help='CSVs listing every module crop of the frames involved (for frame references)')
    parser.add_argument('--count', type=int, default=600, help='synthetic positives (and as many shams)')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    from train_cls import image_level
    read = lambda p: [r['path'] for r in csv.DictReader(open(p, encoding='utf-8'))]
    donors, normals, targets = read(args.donors), read(args.normals), read(args.targets)
    by_frame = defaultdict(list)
    for path in args.context:
        for p in read(path):
            by_frame[frame_of(p)].append(p)
    needed = {frame_of(p) for p in donors + normals + targets}
    reference = {}
    for f in needed:
        crops = by_frame.get(f)
        if not crops:
            raise ValueError(f'No context crops for frame {f}')
        reference[f] = float(np.median([image_level(cv2.imread(p)) for p in crops]))
    rng = random.Random(args.seed)
    args.out.mkdir(parents=True, exist_ok=False)
    rows = []
    for n in range(args.count):
        for cls, pool in ((1, donors), (0, normals)):
            donor = rng.choice(pool)
            target = rng.choice([t for t in rng.sample(targets, min(20, len(targets))) if frame_of(t) != frame_of(donor)]
                                or targets)
            image = cv2.imread(donor)
            if image is None:
                raise RuntimeError(donor)
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
            shifted = np.clip(gray - reference[frame_of(donor)] + reference[frame_of(target)], 0, 255).astype(np.uint8)
            path = args.out / f'cp{cls}_{n:05d}.jpg'
            cv2.imwrite(str(path), cv2.cvtColor(shifted, cv2.COLOR_GRAY2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
            rows.append({'path': str(path), 'cls': cls})
    with open(args.out / 'index.csv', 'w', newline='') as stream:
        w = csv.DictWriter(stream, fieldnames=['path', 'cls'])
        w.writeheader()
        w.writerows(rows)
    print('synthetic', len(rows), 'frames referenced', len(reference))


if __name__ == '__main__':
    main()
