"""Compare fixed and site-wise Otsu thresholds on saved IR validation crop scores."""
import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from calibrate_classifier import binary_metrics
from diag_oof_audit import oof_scores
from rootcause import CATEGORIES


IR_CAUSES = [cause for cause in CATEGORIES if cause.startswith("H_")]


def otsu_calls(scores):
    """Split the site's unlabeled scores into two classes on a 256-level scale."""
    low, high = scores.min(), scores.max()
    if low == high:
        return scores >= 0.5
    levels = np.rint(255 * (scores - low) / (high - low)).astype(np.uint8)
    _, mask = cv2.threshold(levels.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    return mask.ravel() > 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, help="runs directory containing pseudo_tracks_20261128")
    parser.add_argument("index", type=Path, help="full training IR crop index.csv")
    args = parser.parse_args()
    with args.index.open(encoding="utf-8", newline="") as stream:
        index = list(csv.DictReader(stream))
    all_causes = Counter(int(row["cls"]) for row in index)
    sites, truths = {}, []
    pooled_calls = {"fixed_050": [], "site_otsu": []}
    for site, (frames, scores, labels) in oof_scores(args.runs, "selftrain").items():
        rows = [row for row in index if row["group"] == site]
        if not rows:
            raise ValueError(f"No crop index rows for {site}")
        causes = np.array([int(row["cls"]) for row in rows])
        truth = causes > 0
        if not np.array_equal(frames, [row["fid"] for row in rows]) or not np.array_equal(labels, truth):
            raise ValueError(f"Crop index and saved validation rows disagree for {site}")
        scores = np.asarray(scores, dtype=np.float64)
        if scores.shape != truth.shape or not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
            raise ValueError(f"Invalid hotspot probabilities for {site}")
        calls = {"fixed_050": scores >= 0.5, "site_otsu": otsu_calls(scores)}
        truths.append(truth)
        normal_frames = set(frames) - set(frames[truth])
        result = {"crops": len(rows), "hotspots": int(truth.sum()),
                  "frames_without_hotspots": len(normal_frames), "causes": {}}
        for method, mask in calls.items():
            pooled_calls[method].append(mask)
            result[method] = binary_metrics(truth, mask, 0.5)
            result[method]["normal_frames_with_alerts"] = len(normal_frames.intersection(frames[mask]))
        for class_id, name in enumerate(IR_CAUSES, start=1):
            selected = causes == class_id
            count = int(selected.sum())
            result["causes"][name] = {
                "training": all_causes[class_id] - count, "held_out": count,
                "fixed_tp": int(calls["fixed_050"][selected].sum()),
                "otsu_tp": int(calls["site_otsu"][selected].sum()),
            }
        result["otsu_missed_crops"] = [
            Path(rows[i]["path"]).name for i in np.flatnonzero(truth & ~calls["site_otsu"])
        ]
        sites[site] = result
    truth = np.concatenate(truths)
    pooled = {method: binary_metrics(truth, np.concatenate(masks), 0.5)
              for method, masks in pooled_calls.items()}
    print(json.dumps({"sites": sites, "pooled": pooled}, indent=2))


if __name__ == "__main__":
    main()
