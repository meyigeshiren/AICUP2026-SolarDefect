"""Find frames that show the same scene and estimate IR-to-IR homographies between them.

Frames are shuffled, so candidate pairs come from global similarity of EO thumbnails (top --neighbours
per frame). Each candidate is verified with SIFT + RANSAC on the EO pair; pairs with at least --eo-inliers
inliers are then registered on the IR pair (SIFT on histogram-equalised luminance, RANSAC). The IR
homography is kept when it has at least --ir-inliers inliers. Output: JSON list of
{a, b, eo_inliers, ir_inliers, H, H_eo}: H maps IR pixel coordinates of a to b, H_eo maps EO
pixel coordinates (original 1920x1080) of a to b.
"""
import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

ARGS = None
FEATURES = {}


def thumb(path):
    im = cv2.resize(cv2.imread(str(path), 0), (96, 54), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    im -= im.mean()
    return im / (np.linalg.norm(im) + 1e-6)


def features(path, size):
    im = cv2.imread(str(path))
    im = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    if size:
        im = cv2.resize(im, size)
    else:
        im = cv2.equalizeHist(im)
    k, d = cv2.SIFT_create(3000).detectAndCompute(im, None)
    return np.float32([x.pt for x in k]), d


def homography(f1, f2):
    (k1, d1), (k2, d2) = f1, f2
    if d1 is None or d2 is None or len(k1) < 10 or len(k2) < 10:
        return None, 0
    m = [a for a, b in cv2.BFMatcher().knnMatch(d1, d2, k=2) if a.distance < 0.75 * b.distance]
    if len(m) < 10:
        return None, 0
    H, mask = cv2.findHomography(k1[[a.queryIdx for a in m]], k2[[a.trainIdx for a in m]], cv2.RANSAC, 4)
    return (H, int(mask.sum())) if H is not None else (None, 0)


def eo_feat(name):
    return features(ARGS.eo / name, (960, 540))


def ir_feat(name):
    return features(ARGS.ir / name, None)


def eo_full(H):
    """EO homography estimated at 960x540, expressed in original 1920x1080 pixel coordinates."""
    S = np.diag([2.0, 2.0, 1.0])
    return (S @ H @ np.linalg.inv(S)).tolist()


def verify(pair):
    a, b = pair
    He, n = homography(FEATURES['eo'][a], FEATURES['eo'][b])
    if n < ARGS.eo_inliers:
        return None
    H, m = homography(FEATURES['ir'][a], FEATURES['ir'][b])
    if H is None or m < ARGS.ir_inliers:
        return {'a': a, 'b': b, 'eo_inliers': n, 'ir_inliers': m, 'H': None, 'H_eo': eo_full(He)}
    return {'a': a, 'b': b, 'eo_inliers': n, 'ir_inliers': m, 'H': H.tolist(), 'H_eo': eo_full(He)}


def main():
    global ARGS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--eo', type=Path, required=True)
    parser.add_argument('--ir', type=Path, required=True)
    parser.add_argument('--neighbours', type=int, default=6)
    parser.add_argument('--eo-inliers', type=int, default=100)
    parser.add_argument('--ir-inliers', type=int, default=25)
    parser.add_argument('--workers', type=int, default=16)
    parser.add_argument('--out', type=Path, required=True)
    ARGS = parser.parse_args()
    names = sorted(p.name for p in ARGS.eo.glob('*.jpg') if (ARGS.ir / p.name).exists())
    with Pool(ARGS.workers) as pool:
        T = np.array(pool.map(thumb, [ARGS.eo / n for n in names]))
        FEATURES['eo'] = dict(zip(names, pool.map(eo_feat, names)))
        FEATURES['ir'] = dict(zip(names, pool.map(ir_feat, names)))
    S = T @ T.T
    np.fill_diagonal(S, -1)
    pairs = sorted({tuple(sorted((names[i], names[int(j)]))) for i in range(len(names))
                    for j in np.argsort(-S[i])[:ARGS.neighbours]})
    with Pool(ARGS.workers) as pool:  # forked workers inherit FEATURES
        found = [r for r in pool.map(verify, pairs) if r]
    ARGS.out.write_text(json.dumps(found))
    print('frames', len(names), 'candidates', len(pairs), 'eo-verified', len(found),
          'ir-registered', sum(r['H'] is not None for r in found))


if __name__ == '__main__':
    main()
