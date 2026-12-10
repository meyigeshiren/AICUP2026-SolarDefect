"""Synthetic anomaly generation (data generation for the few-shot classes).

Normal modules in training frames are turned into anomalies with procedural defects drawn
inside the module polygon; the module's label is switched, so YOLO gets extra positives:

EO crack styles (seen in the three real crack groups):
  - chips:   a few small bright irregular blobs (glass chipped off, G01)
  - shatter: dense web of thin bright cracks over part of the module (G04)
  - impact:  radial cracks from one impact point near an edge (G07)
IR hotspot styles:
  - cell:    one or two cell-sized hot squares
  - string:  a whole third of the module uniformly hotter (bypass diode)

    python src/synth.py --yolo work/yolo_all --per-image 1
writes extra images + labels into <yolo>/<mod>/train as syn_*.jpg / syn_*.txt
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from crops import order_quad, polygon_points
from irnorm import ir_to_gray
from prepare_data import NAMES, TRAIN, yolo_segment

rng = np.random.default_rng(0)


def quad_frame(q):
    """Affine helpers: map unit square (u, v) in [0,1]^2 to the module quad."""
    tl, tr, br, bl = q

    def at(u, v):
        top = tl + (tr - tl) * u
        bot = bl + (br - bl) * u
        return top + (bot - top) * v
    return at


def draw_chips(img, at, size):
    for _ in range(rng.integers(1, 5)):
        c = at(rng.uniform(0.1, 0.9), rng.uniform(0.1, 0.9))
        r = size * rng.uniform(0.015, 0.04)
        n = rng.integers(5, 9)
        ang = np.sort(rng.uniform(0, 2 * np.pi, n))
        pts = np.stack([c[0] + r * rng.uniform(0.5, 1.2, n) * np.cos(ang),
                        c[1] + r * rng.uniform(0.5, 1.2, n) * np.sin(ang)], 1)
        col = int(rng.integers(200, 256))
        cv2.fillPoly(img, [pts.astype(np.int32)], (col, col, col), cv2.LINE_AA)


def crack_path(start, size, steps):
    pts = [np.array(start, np.float32)]
    ang = rng.uniform(0, 2 * np.pi)
    for _ in range(steps):
        ang += rng.normal(0, 0.5)
        pts.append(pts[-1] + size * rng.uniform(0.01, 0.03) * np.array([np.cos(ang), np.sin(ang)]))
    return np.array(pts)


def draw_shatter(img, at, size, mask):
    layer = np.zeros_like(img)
    cx, cy = rng.uniform(0.2, 0.8), rng.uniform(0.2, 0.8)
    for _ in range(rng.integers(15, 40)):
        s = at(np.clip(cx + rng.normal(0, 0.25), 0, 1), np.clip(cy + rng.normal(0, 0.25), 0, 1))
        p = crack_path(s, size, int(rng.integers(5, 20)))
        col = int(rng.integers(150, 255))
        cv2.polylines(layer, [p.astype(np.int32)], False, (col, col, col), 1, cv2.LINE_AA)
    # speckle of glass fragments
    sp = (rng.random(img.shape[:2]) < 0.02).astype(np.uint8) * 255
    layer = np.maximum(layer, cv2.merge([sp, sp, sp]) // 2)
    a = rng.uniform(0.4, 0.9)
    m = mask[..., None] > 0
    img[:] = np.where(m, np.clip(img + a * layer, 0, 255), img).astype(np.uint8)


def draw_impact(img, at, size):
    c = at(rng.uniform(0.1, 0.9), rng.choice([rng.uniform(0.02, 0.15), rng.uniform(0.85, 0.98)]))
    for _ in range(rng.integers(6, 14)):
        p = crack_path(c, size, int(rng.integers(8, 25)))
        col = int(rng.integers(120, 230))
        cv2.polylines(img, [p.astype(np.int32)], False, (col, col, col), 1, cv2.LINE_AA)
    cv2.circle(img, tuple(int(x) for x in c), int(size * 0.02), (40, 40, 40), -1, cv2.LINE_AA)


def draw_hot_cell(img, at, size):
    for _ in range(rng.integers(1, 3)):
        u, v = rng.integers(0, 6) / 6, rng.integers(0, 10) / 10
        cell = np.array([at(u, v), at(u + 1 / 6, v), at(u + 1 / 6, v + 0.1), at(u, v + 0.1)])
        layer = np.zeros(img.shape[:2], np.float32)
        cv2.fillPoly(layer, [cell.astype(np.int32)], 1.0)
        layer = cv2.GaussianBlur(layer, (0, 0), max(1, size * 0.01))
        img[:] = np.clip(img + rng.uniform(40, 90) * layer[..., None], 0, 255).astype(np.uint8)


def draw_hot_string(img, at, size):
    k = rng.integers(0, 3)
    s = np.array([at(k / 3, 0), at((k + 1) / 3, 0), at((k + 1) / 3, 1), at(k / 3, 1)])
    layer = np.zeros(img.shape[:2], np.float32)
    cv2.fillPoly(layer, [s.astype(np.int32)], 1.0)
    layer = cv2.GaussianBlur(layer, (0, 0), 1.5)
    img[:] = np.clip(img + rng.uniform(25, 60) * layer[..., None], 0, 255).astype(np.uint8)


def synthesize(mod, img, shapes):
    """Turn 1-2 normal modules into anomalies. Returns new image + shapes."""
    img = img.copy() if mod == "EO" else ir_to_gray(img)
    shapes = [dict(s) for s in shapes]
    normal = [i for i, s in enumerate(shapes) if s["label"] == "solar_panel"]
    if not normal:
        return None
    for i in rng.choice(normal, size=min(len(normal), int(rng.integers(1, 3))), replace=False):
        q = order_quad(shapes[i]["points"])
        at = quad_frame(q)
        size = float(np.sqrt(cv2.contourArea(q.astype(np.float32))))
        mask = np.zeros(img.shape[:2], np.uint8)
        cv2.fillPoly(mask, [np.asarray(polygon_points(shapes[i]["points"]), np.int32)], 255)
        work = img.copy()
        if mod == "EO":
            style = rng.choice(["chips", "shatter", "impact"])
            {"chips": lambda: draw_chips(work, at, size),
             "shatter": lambda: draw_shatter(work, at, size, mask),
             "impact": lambda: draw_impact(work, at, size)}[style]()
            shapes[i]["label"] = "crack"
        else:
            (draw_hot_string if rng.random() < 0.35 else draw_hot_cell)(work, at, size)
            shapes[i]["label"] = "hotspot"
        m = mask[..., None] > 0
        img = np.where(m, work, img)  # defects never leak outside the module
    return img, shapes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--yolo", required=True, help="YOLO dataset root made by prepare_data.py")
    ap.add_argument("--mods", default="EO,IR")
    ap.add_argument("--per-image", type=int, default=1)
    ap.add_argument("--frac", type=float, default=0.5, help="fraction of train frames to synthesize from")
    a = ap.parse_args()
    for mod in a.mods.split(","):
        out = Path(a.yolo) / mod / "train"
        stems = sorted(p.stem for p in (out / "images").glob("train_*.jpg") if "_cm" not in p.stem)
        n = 0
        for stem in stems:
            if rng.random() > a.frac:
                continue
            d = json.load(open(TRAIN / mod / "label" / f"{stem}.json", encoding="utf-8"))
            img = cv2.imread(str(TRAIN / mod / "image" / f"{stem}.jpg"))
            w, h = d["imageWidth"], d["imageHeight"]
            for k in range(a.per_image):
                r = synthesize(mod, img, d["shapes"])
                if r is None:
                    continue
                im, shapes = r
                name = f"syn_{stem}_{k}"
                cv2.imwrite(str(out / "images" / f"{name}.jpg"), im)
                lines = []
                for s in shapes:
                    lines.append(yolo_segment(NAMES[mod].index(s["label"]), s["points"], w, h))
                (out / "labels" / f"{name}.txt").write_text("\n".join(lines))
                n += 1
        print(mod, "synthetic images:", n)


if __name__ == "__main__":
    main()
