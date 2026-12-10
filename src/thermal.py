"""Physics-based hotspot scoring for IR modules (few-shot: a handful of features + logistic regression).

A hotspot is a module that is locally hotter than itself and than its neighbours in the
same frame. Features per module (on the warped, gray-normalised crop):
  hot-tail contrast (p99 / p99.9 minus median), hot-area fraction, column/row third
  imbalance (a whole hot string = bypass diode), median, std;
each also taken relative to the frame's median module, which removes palette, exposure and
ambient differences between sites.

    python src/thermal.py            # leave-one-group-out report + fit final model
"""
import csv
import glob
import json
import os
import pickle
from pathlib import Path

import cv2
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from crops import warp_module
from irnorm import ir_to_gray
from prepare_data import GROUPS, TRAIN
from rootcause import categorize

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "work" / "thermal.pkl"
PALETTES = [cv2.COLORMAP_INFERNO, cv2.COLORMAP_MAGMA, cv2.COLORMAP_HOT, cv2.COLORMAP_PLASMA]
NAMES = ["p99", "p999", "hotfrac", "colthird", "rowthird", "med", "std"]


def module_features(gray_img, polys):
    """gray_img: BGR image already passed through ir_to_gray. Returns (n, 14) array."""
    raw = []
    for q in polys:
        c = warp_module(gray_img, q, "IR")[8:-8, 8:-8, 0].astype(np.float32)
        med = np.median(c)
        cols, rows = c.mean(0), c.mean(1)
        ct = [cols[i * len(cols) // 3:(i + 1) * len(cols) // 3].mean() for i in range(3)]
        rt = [rows[i * len(rows) // 3:(i + 1) * len(rows) // 3].mean() for i in range(3)]
        raw.append([np.percentile(c, 99) - med, np.percentile(c, 99.9) - med, (c > med + 15).mean(),
                    max(ct) - min(ct), max(rt) - min(rt), med, c.std()])
    raw = np.array(raw, np.float32).reshape(-1, len(NAMES))
    rel = raw - np.median(raw, axis=0) if len(raw) else raw
    return np.hstack([raw, rel])


def training_table(augment=True):
    groups = {r["frame_id"]: r["group"] for r in csv.DictReader(open(GROUPS))}
    X, y, g, cat = [], [], [], []
    rng = np.random.default_rng(0)
    for js in sorted(glob.glob(str(TRAIN / "IR" / "label" / "*.json"))):
        fid = os.path.basename(js)[:-5]
        shapes = json.load(open(js, encoding="utf-8"))["shapes"]
        img = cv2.imread(str(TRAIN / "IR" / "image" / f"{fid}.jpg"))
        views = [ir_to_gray(img)]
        if augment:  # test IR is partly pseudo-colour: add a palette -> gray view
            fake = cv2.applyColorMap(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), int(rng.choice(PALETTES)))
            fake[img.max(axis=2) <= 8] = 0
            views.append(ir_to_gray(fake))
        for v in views:
            X.append(module_features(v, [s["points"] for s in shapes]))
            for s in shapes:
                y.append(s["label"] != "solar_panel")
                g.append(groups[fid])
                cat.append(categorize(s["label"], s["reason"]) if s["label"] != "solar_panel" else "normal")
    return np.vstack(X), np.array(y), np.array(g), np.array(cat)


def make_clf():
    # balanced weights matter a lot here (AUC 0.87 -> 0.99 leave-one-group-out)
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000, class_weight="balanced"))


def main():
    X, y, g, cat = training_table()
    P = np.zeros(len(y))
    for grp in np.unique(g):
        m = g == grp
        P[m] = make_clf().fit(X[~m], y[~m]).predict_proba(X[m])[:, 1]
    print(f"leave-one-group-out AUC {roc_auc_score(y, P):.4f} AP {average_precision_score(y, P):.4f}")
    for grp in np.unique(g[y]):
        m = g == grp
        print(f"  {grp}: AP {average_precision_score(y[m], P[m]):.3f} (n={y[m].sum()})")
    for t in (0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99):
        pr = P >= t
        tp = (pr & y).sum()
        print(f"  t={t}: P {tp / max(pr.sum(), 1):.3f} R {tp / y.sum():.3f} F1 {2 * tp / (pr.sum() + y.sum()):.3f}")
    # second model: anomaly category from the same features (bypass vs. local hotspot)
    clf = make_clf().fit(X, y)
    cats = sorted(set(cat[y]))
    cat_clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000, class_weight="balanced")).fit(X[y], cat[y])
    pickle.dump({"clf": clf, "cat_clf": cat_clf, "cats": cats}, open(MODEL, "wb"))
    print("saved", MODEL)


if __name__ == "__main__":
    main()
