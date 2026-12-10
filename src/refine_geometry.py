"""Snap detected module outlines to image foreground components, automatically.

Only accepts one-to-one, similar-sized component matches. Unmatched detections
remain unchanged; this never reads annotations or labels from images.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from evaluate import iou, match, to_poly

ROOT = Path(__file__).resolve().parents[1]


def components(image, threshold=16):
    mask = (image.max(axis=2) > threshold).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for contour in contours:
        if cv2.contourArea(contour) < 200:
            continue
        hull = cv2.convexHull(contour)
        perimeter = cv2.arcLength(hull, True)
        points = cv2.approxPolyDP(hull, .01 * perimeter, True).reshape(-1, 2)
        # Merged modules and severely clipped patches cannot safely define a quad.
        if len(points) != 4:
            continue
        geom = to_poly(points.tolist())
        if geom is None or cv2.contourArea(contour) / geom.area < .9:
            continue
        out.append(points.astype(float).tolist())
    return out


def refine(image, objects, threshold):
    quads = components(image, threshold)
    gs = [to_poly(o["points"]) for o in objects]
    ps = [to_poly(q) for q in quads]
    changed = 0
    for gi, pi in match(gs, ps):
        ratio = ps[pi].area / gs[gi].area
        # Reject undersegmented connected regions and fragments.
        if .7 <= ratio <= 1.4 and iou(gs[gi], ps[pi])[0] >= .7:
            objects[gi]["points"] = quads[pi]
            changed += 1
    return changed


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", choices=["val", "test"], required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threshold", type=int, default=16)
    a = ap.parse_args()
    cv2.setNumThreads(1)
    data = json.loads(Path(a.base).read_text(encoding="utf-8"))
    folder, split = ("9_16_train_set", "train") if a.split == "val" else ("9_30_test_set", "test")
    count = 0
    for key, objects in data.items():
        mod = Path(key).parts[1]
        path = ROOT / "data" / folder / split / mod / "image" / Path(key).name
        image = cv2.imread(str(path))
        if image is None:
            raise FileNotFoundError(path)
        count += refine(image, objects, a.threshold)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(f"wrote {out}: {count} polygons refined", flush=True)


if __name__ == "__main__":
    main()
