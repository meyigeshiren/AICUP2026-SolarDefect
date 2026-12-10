"""Audit names, modality coordinates, group coverage, and native module scale.

Test inputs are used only for automatic aggregate image/geometry statistics;
no test labels are inferred and predictions are never modified.
"""
import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def geometry(points):
    xs, ys = zip(*points)
    if len(points) == 2:
        area = abs((xs[1] - xs[0]) * (ys[1] - ys[0]))
    else:
        area = abs(sum(xs[i] * ys[(i + 1) % len(xs)] - xs[(i + 1) % len(xs)] * ys[i] for i in range(len(xs)))) / 2
    return {"area": area, "width": max(xs) - min(xs), "height": max(ys) - min(ys),
            "short_side": min(max(xs) - min(xs), max(ys) - min(ys)), "sqrt_area": math.sqrt(area)}


def summary(rows):
    if not rows:
        return {"n": 0}
    return {"n": len(rows), **{key: dict(zip(["p10", "median", "p90"], map(float, np.quantile([r[key] for r in rows], [.1, .5, .9]))))
                               for key in rows[0]}}


def audit(prediction_path):
    groups = {r["frame_id"]: r["group"] for r in csv.DictReader(open(ROOT / "data/supplement/SolarDefectDataset_supplement/train_groups.csv"))}
    errors = []
    counts = defaultdict(Counter)
    scales = defaultdict(list)
    dimensions = defaultdict(Counter)
    for mod in ("EO", "IR"):
        for path in sorted((ROOT / "data/9_16_train_set/train" / mod / "label").glob("*.json")):
            data = json.loads(path.read_text(encoding="utf-8"))
            image = path.parents[1] / "image" / f"{path.stem}.jpg"
            with Image.open(image) as im:
                w, h = im.size
            if (w, h) != (data["imageWidth"], data["imageHeight"]):
                errors.append({"type": "annotation_image_size_mismatch", "path": str(path)})
            name = Path(data.get("imagePath", "").replace("\\", "/")).stem
            if name and name != path.stem:
                errors.append({"type": "imagePath_stem_mismatch", "path": str(path), "imagePath": name})
            dimensions[f"train_{mod}"][f"{w}x{h}"] += 1
            for obj in data["shapes"]:
                label = obj["label"]
                counts[f"{mod}/{groups[path.stem]}"][label] += 1
                if (mod == "EO" and label == "hotspot") or (mod == "IR" and label == "crack"):
                    errors.append({"type": "wrong_training_modality", "path": str(path), "label": label})
                row = geometry(obj["points"])
                row["fraction_of_image"] = row["area"] / (w * h)
                scales[f"train_{mod}_{label}"].append(row)
                if mod == "EO" and label == "crack":
                    scales[f"train_EO_crack_{groups[path.stem]}"].append(row)
    pred = json.loads(Path(prediction_path).read_text(encoding="utf-8"))
    with open(ROOT / "data/evaluation_kit/author-kit_1012/test_images.csv", newline="", encoding="utf-8-sig") as f:
        expected = {r["filename"] for r in csv.DictReader(f)}
    if set(pred) != expected:
        errors.append({"type": "test_key_mismatch", "missing": sorted(expected - set(pred)), "extra": sorted(set(pred) - expected)})
    for key, objects in pred.items():
        mod = Path(key).parts[1]
        image = ROOT / "data/9_30_test_set" / key
        with Image.open(image) as im:
            w, h = im.size
        dimensions[f"test_{mod}"][f"{w}x{h}"] += 1
        for obj in objects:
            if (mod == "EO" and obj["label"] == "hotspot") or (mod == "IR" and obj["label"] == "crack"):
                errors.append({"type": "wrong_prediction_modality", "key": key, "label": obj["label"]})
            if any(x < -1 or y < -1 or x > w + 1 or y > h + 1 for x, y in obj["points"]):
                errors.append({"type": "prediction_out_of_bounds", "key": key, "label": obj["label"]})
            row = geometry(obj["points"])
            row["fraction_of_image"] = row["area"] / (w * h)
            scales[f"test_{mod}_all_predictions"].append(row)
            scales[f"test_{mod}_{obj['label']}_predictions"].append(row)
    return {"errors": errors, "image_sizes": dimensions, "train_group_classes": counts,
            "native_pixel_scale": {key: summary(rows) for key, rows in scales.items()},
            "note": "Test statistics describe model predictions, not unknown test GT. No cross-modal point transfer is performed."}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    report = audit(a.pred)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
