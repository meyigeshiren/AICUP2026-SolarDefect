"""Use visible panel boundaries to choose between a detector outline and its TTA refinement."""
import argparse
from collections import Counter
import json
from pathlib import Path

import cv2
import numpy as np

from score_ir_detector_crops import digest


def vertices(points):
    poly = np.asarray(points, dtype=np.float32)
    if poly.shape == (2, 2):
        (x0, y0), (x1, y1) = poly
        return np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
    return poly


def halfway(before, after):
    if before.shape != (4, 2) or after.shape != (4, 2):
        return None
    candidates = [np.roll(p, shift, axis=0) for p in (after, after[::-1]) for shift in range(4)]
    aligned = min(candidates, key=lambda p: np.sum((p - before) ** 2))
    middle = (before + aligned) / 2
    return middle if cv2.isContourConvex(middle) and cv2.contourArea(middle) > 1 else None


def edge_support(polygon, gx, gy):
    edges = np.roll(polygon, -1, axis=0) - polygon
    lengths = np.linalg.norm(edges, axis=1)
    if len(edges) < 3 or (lengths < 1).any():
        return -np.inf
    normal = np.column_stack((-edges[:, 1], edges[:, 0])) / lengths[:, None]
    centers = polygon[:, None] + np.linspace(.1, .9, 24, dtype=np.float32)[None, :, None] * edges[:, None]
    offsets = np.float32([-4, -1, 0, 1, 4])
    sample = centers[:, :, None, :] + normal[:, None, None, :] * offsets[None, None, :, None]
    x, y = (np.ascontiguousarray(sample[..., axis].reshape(len(edges), -1)) for axis in (0, 1))
    dx, dy = [cv2.remap(g, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).reshape(sample.shape[:-1]) for g in (gx, gy)]
    gradient = np.abs(dx * normal[:, None, None, 0] + dy * normal[:, None, None, 1])
    ridge = (.25 * gradient[:, :, 1] + .5 * gradient[:, :, 2] + .25 * gradient[:, :, 3]
             - .25 * (gradient[:, :, 0] + gradient[:, :, 4]))
    return float(np.median(ridge, axis=1).mean())


def choose(before, after, gx, gy, mode):
    old, new = vertices(before), vertices(after)
    half = halfway(old, new)
    if mode == "half":
        return (before, "original") if half is None else (half.round(3).tolist(), "half")
    choices = [("original", old, before), ("tta", new, after)]
    if half is not None:
        choices.append(("half", half, half.round(3).tolist()))
    name, _, selected = max(choices, key=lambda item: edge_support(item[1], gx, gy))
    return selected, name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "tta", "images", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--mode", required=True, choices=["half", "edge"])
    args = parser.parse_args()
    cv2.setNumThreads(1)
    manifest = args.out.with_suffix(".manifest.json")
    if args.out.exists() or manifest.exists():
        parser.error("Choose a fresh output path")
    base, refined = (json.loads(p.read_bytes()) for p in (args.base, args.tta))
    if base.keys() != refined.keys():
        raise ValueError("Mismatched input frames")
    counts = Counter()
    for key, rows in base.items():
        if "/EO/" not in key:
            continue
        gx = gy = None
        if args.mode == "edge":
            image = cv2.imread(str(args.images / Path(key).name), cv2.IMREAD_GRAYSCALE)
            if image is None:
                raise ValueError(f"Missing source image {key}")
            smooth = cv2.GaussianBlur(image, (3, 3), .8)
            gx, gy = [cv2.Scharr(smooth, cv2.CV_32F, 1-axis, axis) for axis in (0, 1)]
        for current, proposed in zip(rows, refined[key], strict=True):
            if {k: v for k, v in current.items() if k != "points"} != {k: v for k, v in proposed.items() if k != "points"}:
                raise ValueError(f"Inputs disagree on an object's label or metadata in {key}")
            if current["points"] != proposed["points"]:
                current["points"], source = choose(current["points"], proposed["points"], gx, gy, args.mode)
                counts[source] += 1
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(base, stream, ensure_ascii=False, allow_nan=False)
    info = {"base_sha256": digest(args.base), "tta_sha256": digest(args.tta), "mode": args.mode,
            "selections": dict(counts), "sha256": digest(args.out)}
    with manifest.open("x", encoding="utf-8") as stream:
        json.dump(info, stream, indent=2, allow_nan=False)
    print(json.dumps(info))


if __name__ == "__main__":
    main()
