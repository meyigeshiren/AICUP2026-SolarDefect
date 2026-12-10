"""Transplant real EO crack modules onto normal modules of other training frames (synthetic data).

Sources are crack polygons (class 1) in the prepared YOLO training split; each is rectified to a
canonical module crop. Targets are training frames; 1-3 normal modules (class 0) per new image are
replaced by a source crop warped into the target quad, colour-matched to the target module
(per-channel mean and standard deviation) and blended with a feathered mask. The replaced polygon
is relabelled crack. Original frames are untouched; new files are prefixed tp_.
"""
import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np

CANON = (256, 400)  # (w, h) portrait


def read_labels(path):
    rows = []
    for line in path.read_text().splitlines():
        v = line.split()
        if len(v) >= 9:
            rows.append((int(v[0]), np.array(v[1:], float).reshape(-1, 2)))
    return rows


def quad(points):
    """Four corners ordered tl, tr, br, bl, long side vertical."""
    p = cv2.boxPoints(cv2.minAreaRect(points.astype(np.float32)))
    s, d = p.sum(1), np.diff(p, axis=1).ravel()
    q = np.array([p[np.argmin(s)], p[np.argmin(d)], p[np.argmax(s)], p[np.argmax(d)]], np.float32)
    if np.linalg.norm(q[1] - q[0]) > np.linalg.norm(q[3] - q[0]):
        q = np.roll(q, 1, axis=0)
    return q


def canonical(image, q):
    w, h = CANON
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32)
    return cv2.warpPerspective(image, cv2.getPerspectiveTransform(q, dst), (w, h), flags=cv2.INTER_AREA)


def poisson_paste(image, crop, q):
    """Seamless clone (cv2.NORMAL_CLONE): keeps the crack's internal gradients and adapts tone to the host."""
    h, w = image.shape[:2]
    cw, ch = CANON
    src = np.array([[0, 0], [cw - 1, 0], [cw - 1, ch - 1], [0, ch - 1]], np.float32)
    warped = cv2.warpPerspective(crop, cv2.getPerspectiveTransform(src, q), (w, h), flags=cv2.INTER_AREA)
    mask = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(mask, q.astype(np.int32), 255)
    mask = cv2.erode(mask, np.ones((3, 3), np.uint8))
    x, y, bw, bh = cv2.boundingRect(mask)
    if bw < 4 or bh < 4 or x < 1 or y < 1 or x + bw >= w - 1 or y + bh >= h - 1:
        return paste(image, crop, q)
    centre = (x + bw // 2, y + bh // 2)
    return cv2.seamlessClone(warped[y:y + bh, x:x + bw], image, mask[y:y + bh, x:x + bw], centre, cv2.NORMAL_CLONE)


def paste(image, crop, q, mean_only=False):
    h, w = image.shape[:2]
    cw, ch = CANON
    src = np.array([[0, 0], [cw - 1, 0], [cw - 1, ch - 1], [0, ch - 1]], np.float32)
    M = cv2.getPerspectiveTransform(src, q)
    warped = cv2.warpPerspective(crop, M, (w, h), flags=cv2.INTER_AREA)
    mask = np.zeros((h, w), np.float32)
    cv2.fillConvexPoly(mask, q.astype(np.int32), 1.0)
    side = max(1.0, min(np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[3] - q[0])))
    mask = cv2.GaussianBlur(mask, (0, 0), max(0.6, side * 0.02))[..., None]
    region = mask[..., 0] > 0.5
    if region.sum() < 16:
        return image
    target = image[region].astype(np.float32)
    source = warped[region].astype(np.float32)
    if mean_only:  # keeps the donor's contrast (thermal signal) and only shifts its level
        matched = warped.astype(np.float32) - source.mean(0) + target.mean(0)
    else:
        matched = (warped.astype(np.float32) - source.mean(0)) / (source.std(0) + 1e-3) * target.std(0) + target.mean(0)
    out = image.astype(np.float32) * (1 - mask) + np.clip(matched, 0, 255) * mask
    return out.astype(np.uint8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train-dir', type=Path, required=True)
    parser.add_argument('--images', type=int, default=600, help='synthetic images to generate')
    parser.add_argument('--min-side', type=float, default=20, help='skip target modules with a shorter side (px)')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--mean-only', action='store_true', help='brightness shift only (recommended for IR)')
    parser.add_argument('--blend', choices=['feather', 'poisson'], default='feather')
    parser.add_argument('--target-dir', type=Path,
                        help='YOLO dir (images/, labels/) whose frames receive the transplants; default: --train-dir. '
                             'Used to paste training cracks onto unlabeled test backgrounds with pseudo panel labels')
    args = parser.parse_args()
    rng = random.Random(args.seed)
    frames = []
    sources = []
    for image_path in sorted((args.train_dir / 'images').glob('*.jpg')):
        if image_path.stem.startswith(('tp_', 'zoom_')):
            continue
        label = args.train_dir / 'labels' / f'{image_path.stem}.txt'
        if not label.exists():
            continue
        rows = read_labels(label)
        if args.target_dir is None:
            frames.append((image_path, label, rows))
        if any(c == 1 for c, _ in rows):
            image = cv2.imread(str(image_path))
            hgt, wid = image.shape[:2]
            for c, p in rows:
                if c == 1:
                    sources.append(canonical(image, quad(p * [wid, hgt])))
    if not sources:
        raise SystemExit('No crack sources in the training split')
    if args.target_dir is not None:
        for image_path in sorted((args.target_dir / 'images').glob('*.jpg')):
            label = args.target_dir / 'labels' / f'{image_path.stem}.txt'
            if label.exists():
                frames.append((image_path, label, read_labels(label)))
    stats = {'sources': len(sources), 'images': 0, 'transplants': 0}
    candidates = [f for f in frames if sum(c == 0 for c, _ in f[2]) >= 1]
    for n in range(args.images):
        image_path, label, rows = rng.choice(candidates)
        image = cv2.imread(str(image_path))
        hgt, wid = image.shape[:2]
        normals = [i for i, (c, p) in enumerate(rows) if c == 0]
        rng.shuffle(normals)
        chosen, lines = [], []
        for i in normals:
            q = quad(rows[i][1] * [wid, hgt])
            if min(np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[3] - q[0])) >= args.min_side:
                chosen.append((i, q))
            if len(chosen) >= rng.randint(1, 3):
                break
        if not chosen:
            continue
        for i, q in chosen:
            crop = rng.choice(sources)
            if rng.random() < 0.5:
                crop = crop[::-1, ::-1].copy()
            image = poisson_paste(image, crop, q) if args.blend == 'poisson' else paste(image, crop, q, args.mean_only)
        changed = {i for i, _ in chosen}
        for i, (c, p) in enumerate(rows):
            cls = 1 if i in changed else c
            lines.append(f"{cls} " + ' '.join(f'{x:.6f} {y:.6f}' for x, y in p))
        name = f'tp_{n:05d}_{image_path.stem}'
        cv2.imwrite(str(args.train_dir / 'images' / f'{name}.jpg'), image, [cv2.IMWRITE_JPEG_QUALITY, 95])
        (args.train_dir / 'labels' / f'{name}.txt').write_text('\n'.join(lines))
        stats['images'] += 1
        stats['transplants'] += len(chosen)
    (args.train_dir.parent / f'crack_transplant_{args.train_dir.name}.json').write_text(json.dumps(stats, indent=2))
    print(stats)


if __name__ == '__main__':
    main()
