"""Learn a crack probability cutoff on one held-out EO site and apply it to a second site."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rootcause import categorize


def read_holdout(directory, groups, site, cn, dino):
    sources = [json.loads(path.read_bytes())["frames"] for path in (cn, dino)]
    expected = {k + ".jpg" for k, v in groups.items() if v == site}
    if any(s.keys() != expected for s in sources):
        raise ValueError(f"Incomplete held-out frames for {site}")
    causes, values = [], []
    for frame in sorted(expected):
        shapes = json.loads((directory / (Path(frame).stem + ".json")).read_bytes())["shapes"]
        if any(set(map(int, s[frame])) != set(range(len(shapes))) for s in sources):
            raise ValueError(f"Missing or extra panel scores in {frame}")
        for i, obj in enumerate(shapes):
            causes.append(categorize("crack", obj["reason"]) if obj["label"] == "crack" else "normal")
            values.append([s[frame][str(i)] for s in sources])
    a, b = np.asarray(values).T
    if not np.all(np.isfinite([a, b])) or min(a.min(), b.min()) < 0 or max(a.max(), b.max()) > 1:
        raise ValueError(f"Invalid class probabilities in {site}")
    return np.array(causes), {"convnext": a, "dino": b, "mean": (a + b) / 2, "geometric": np.sqrt(a * b)}


def calibration_cut(causes, scores):
    precision, recall, cuts = precision_recall_curve(causes != "normal", scores)
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-15)
    return float(cuts[np.flatnonzero(f1 == f1.max())[-1]])


def metrics(causes, scores, cutoff):
    keep, positive = scores >= cutoff, causes != "normal"
    tp, fp, fn = int((keep & positive).sum()), int((keep & ~positive).sum()), int((~keep & positive).sum())
    return {"cutoff": cutoff, "tp": tp, "fp": fp, "fn": fn, "crop_F1": 2 * tp / (2 * tp + fp + fn),
            "hits_by_cause": dict(Counter(causes[keep & positive]))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("labels", "groups", "g01-cn", "g01-dino", "g04-cn", "g04-dino", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new report path")
    with args.groups.open(encoding="utf-8-sig", newline="") as stream:
        groups = {r["frame_id"]: r["group"] for r in csv.DictReader(stream)}
    folds = {s: read_holdout(args.labels, groups, s, getattr(args, s.lower()+"_cn"), getattr(args, s.lower()+"_dino"))
             for s in ("G01", "G04")}
    report = {"input_sha256": {}, "sites": {}}
    for key in ("groups", "g01_cn", "g01_dino", "g04_cn", "g04_dino"):
        with getattr(args, key).open("rb") as stream:
            report["input_sha256"][key] = hashlib.file_digest(stream, "sha256").hexdigest()
    for target, source in (("G04", "G01"), ("G01", "G04")):
        causes, models = folds[target]
        source_causes, source_models = folds[source]
        results = {}
        for name, scores in models.items():
            cut = calibration_cut(source_causes, source_models[name])
            results[name] = {"AP": float(average_precision_score(causes != "normal", scores)),
                             "fixed": metrics(causes, scores, .5), "other_site": metrics(causes, scores, cut)}
        report["sites"][target] = {"source_site": source, "cause_totals": dict(Counter(causes)), "methods": results}
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    for site, data in report["sites"].items():
        print(site, {k: (round(v["AP"], 5), round(v["other_site"]["crop_F1"], 5)) for k, v in data["methods"].items()})


if __name__ == "__main__":
    main()
