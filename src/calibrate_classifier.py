"""Choose a candidate anomaly threshold from held-out crop predictions.

Crop F1 is not polygon TIoU or a competition score. Verify the selected threshold
again on detected polygons before generating a submission.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def binary_metrics(y, p, threshold):
    predicted = p >= threshold
    tp = int((predicted & y).sum())
    fp = int((predicted & ~y).sum())
    fn = int((~predicted & y).sum())
    return {"tp": tp, "fp": fp, "fn": fn, "precision": tp / max(tp + fp, 1),
            "recall": tp / max(tp + fn, 1), "F1": 2 * tp / max(2 * tp + fp + fn, 1)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True, help="*_val_best.npz written with the selected checkpoint")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    data = np.load(a.input, allow_pickle=False)
    y, p = data["labels"] > 0, 1 - data["probabilities"][:, 0]
    thresholds = [round(t, 3) for t in np.linspace(.025, .975, 39)]
    rows = [{"threshold": t, **binary_metrics(y, p, t)} for t in thresholds]
    best = max(rows, key=lambda r: (r["F1"], r["precision"]))
    report = {"best_crop_F1": best, "by_group": {
        str(g): binary_metrics(y[data['groups'] == g], p[data['groups'] == g], best['threshold'])
        for g in np.unique(data['groups'])}, "thresholds": rows,
        "note": "Chosen on held-out crops. Not an official score; validate with detected polygons."}
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "thresholds"}, indent=2))


if __name__ == "__main__":
    main()
