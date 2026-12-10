"""Training-holdout-only resolution stress test; no test labels or predictions.

Reports crop classification metrics, never a competition score.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from torch.utils.data import DataLoader, Dataset

from train_cls import ROOT, extract, make_model, predict, preprocess
from resolution import reduce_detail


def metrics(labels, scores, threshold):
    y, pr = labels > 0, scores >= threshold
    tp, fp, fn = int((pr & y).sum()), int((pr & ~y).sum()), int((~pr & y).sum())
    result = {"n": len(y), "positives": int(y.sum()), "threshold": threshold, "tp": tp, "fp": fp, "fn": fn,
              "precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1),
              "F1": 2 * tp / max(2 * tp + fp + fn, 1), "false_positive_rate": fp / max(int((~y).sum()), 1)}
    if y.any() and (~y).any():
        p, r, t = precision_recall_curve(y, scores)
        f = 2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-12)
        i = int(np.argmax(f))
        result.update(AP=float(average_precision_score(y, scores)), AUC=float(roc_auc_score(y, scores)),
                      best_crop_F1=float(f[i]), best_crop_threshold=float(t[i]))
    return result


class ScaledCrops(Dataset):
    def __init__(self, rows, scale):
        self.rows, self.scale = rows, scale

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        image = cv2.imread(row["path"])
        if image is None:
            raise FileNotFoundError(row["path"])
        if self.scale < 1:
            image = reduce_detail(image, self.scale)
        return preprocess(image, "EO"), int(row["cls"])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--scales", default="1,0.5,0.25")
    ap.add_argument("--threshold", type=float, default=.975)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Cloud GPU is unavailable; refusing local/CPU inference.")
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    checkpoint = torch.load(a.checkpoint, map_location="cpu")
    heldout, training = set(checkpoint["val_groups"]), set(checkpoint["train_groups"])
    if heldout & training or not heldout:
        raise ValueError("Invalid group provenance")
    rows = [r for r in extract("EO", ROOT / "work/crops/EO") if r["group"] in heldout]
    labels = np.array([int(r["cls"]) for r in rows])
    frames = np.array([r["fid"] for r in rows])
    groups = np.array([r["group"] for r in rows])
    model = make_model("EO", pretrained=False).cuda().eval()
    model.load_state_dict(checkpoint["state_dict"])
    report = {"checkpoint": str(a.checkpoint), "val_groups": sorted(heldout), "scales": {},
              "note": "Training-holdout crop resolution stress only. Downsampling occurs before preprocessing; no test labels, polygon score, or leaderboard estimate."}
    for scale in map(float, a.scales.split(",")):
        if not 0 < scale <= 1:
            raise ValueError("Scale must be in (0,1]")
        cache = a.checkpoint.with_name("EO_val_best.npz")
        probability = None
        if scale == 1 and cache.exists():
            data = np.load(cache, allow_pickle=False)
            if np.array_equal(data["labels"], labels) and np.array_equal(data["frames"], frames):
                probability = data["probabilities"]
        if probability is None:
            loader = DataLoader(ScaledCrops(rows, scale), batch_size=a.batch, num_workers=a.workers)
            probability = predict(model, loader, torch.device("cuda"))
        scores = 1 - probability[:, 0]
        result = {"overall": metrics(labels, scores, a.threshold), "by_group": {
            str(g): metrics(labels[groups == g], scores[groups == g], a.threshold) for g in np.unique(groups)}}
        report["scales"][str(scale)] = result
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        print("RESOLUTION", scale, json.dumps(result["overall"]), flush=True)


if __name__ == "__main__":
    main()
