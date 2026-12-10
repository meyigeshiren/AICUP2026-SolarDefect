"""Populate a v77-geometry IR payload with the photo-relative Raptor-only specialist."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from irnorm import ir_to_gray
from rootcause import categorize
from rule_reason_candidate import best_sentences, cause
from thermal import module_features


V77 = "40e4a50ad29da4603a627ba688ad84f2d5bf3a0cc8b0d2dca4ff8c4e73c6c76a"
V70 = "733af835f7e0d22019a2e34be0838beea4c3c51029687f430738a701fdc4dca9"
RAPTOR = ("raptor0", "raptor1", "raptor2")
RARE = {"H_bypass", "H_cellcrack"}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def columns(frames, probabilities):
    frames = np.asarray(frames)
    p = np.asarray(probabilities, dtype=float)
    if len(p) != len(frames) or not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise ValueError("Expected one finite Raptor probability per detector panel")
    p = np.clip(p, 1e-6, 1 - 1e-6)
    logits = np.log(p / (1 - p))
    relative = np.empty_like(logits)
    for frame in np.unique(frames):
        ids = frames == frame
        relative[ids] = logits[ids] - np.median(logits[ids])
    return np.column_stack([logits, relative])


def predict(head, x):
    z = ((x - head["mean"]) / head["scale"]) @ head["coef"] + head["intercept"]
    return 1 / (1 + np.exp(-np.clip(z, -80, 80)))


def fit(x, y):
    scaler = StandardScaler().fit(x)
    model = LogisticRegression(C=1.0, max_iter=400).fit(scaler.transform(x), y)
    head = {"mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
            "coef": model.coef_[0].tolist(), "intercept": float(model.intercept_[0])}
    p, r, t = precision_recall_curve(y, predict(head, x))
    f = 2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-12)
    head["threshold"] = float(t[np.argmax(f)])
    return head


def fit_verified(raw, controls):
    reports = controls["cameras"]["palette"]
    frames, truth = raw["frames"], raw["truth"].astype(bool)
    if (len(np.unique(frames)), len(frames), int(truth.sum())) != (17, 1362, 64):
        raise ValueError("Wrong external palette calibration set")
    if tuple(raw["weights"]) != tuple(controls["weights"][m] for m in RAPTOR):
        raise ValueError("External specialist weights differ")
    x = columns(frames, raw["probability"])
    oof = np.empty(len(truth))
    calls = np.zeros(len(truth), dtype=bool)
    tested = np.zeros(len(truth), dtype=int)
    for fold in reports["folds"]:
        idx = np.isin(frames, fold["heldout"])
        if not idx.any() or truth[~idx].sum() != fold["train_positives"]:
            raise ValueError("External whole-photograph holdout differs")
        head = fit(x[~idx], truth[~idx])
        oof[idx] = predict(head, x[idx])
        calls[idx] = oof[idx] >= head["threshold"]
        tested[idx] += 1
    if not np.all(tested == 1):
        raise ValueError("Missing or overlapping external validation photos")
    tp, fp, fn = int((truth & calls).sum()), int((~truth & calls).sum()), int((truth & ~calls).sum())
    actual = {"tp": tp, "fp": fp, "fn": fn, "count": int(calls.sum()), "F1": 2 * tp / (2 * tp + fp + fn),
              "AP": float(average_precision_score(truth, oof))}
    reference = reports["metrics"]["expert_only_auto_count"]
    if any(actual[k] != reference[k] for k in ("tp", "fp", "fn", "count", "F1")) or abs(actual["AP"]-reference["AP"]) > .0001:
        raise ValueError(f"Cannot reproduce the designated single expert: {actual} vs {reference}")
    return fit(x, truth), actual


def poly(points):
    return tuple(tuple(point) for point in points)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "controls", "calibration", "expert", "clusters", "matrix", "images", "out"):
        p.add_argument("--" + name, required=True, type=Path)
    args = p.parse_args()
    manifest = args.out.with_suffix(".manifest.json")
    if args.out.exists() or manifest.exists():
        raise FileExistsError(args.out)
    if digest(args.reference) != V77:
        raise ValueError("Expected the original v77 anchor")
    read = lambda path: json.loads(path.read_bytes())
    expert, controls = read(args.expert), read(args.controls)
    if (expert["raw_sha256"] != V70 or expert["view_order"] != ["original", "horizontal_flip"] or
            set(expert["models"]) != set(RAPTOR) or any(expert["models"][m]["sha256"] != controls["weights"][m] for m in RAPTOR)):
        raise ValueError("Unexpected specialist score provenance")
    with np.load(args.calibration) as raw:
        head, oof = fit_verified(raw, controls)
    payload = read(args.reference)
    if json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8") != args.reference.read_bytes():
        raise ValueError("Cannot reproduce v77's original JSON serialization exactly")
    flags = read(args.clusters)["palette"]
    keys = sorted(k for k in payload if "/IR/" in k)
    palette = [k for k in keys if flags[Path(k).name]]
    if len(palette) != 200 or len(keys) != 696 or set(keys) != set(expert["frames"]):
        raise ValueError("Expected the documented v77 render grouping")
    protected_frames = {k: json.dumps(v, ensure_ascii=False, allow_nan=False).encode() for k,v in payload.items() if k not in set(palette)}
    rows, frame_ids, probs, incumbent, rare = [], [], [], [], []
    rare_text = {}
    for k in palette:
        original = payload[k]
        lookup = {poly(o["points"]): i for i, o in enumerate(original)}
        if len(lookup) != len(original):
            raise ValueError(f"Duplicate v77 polygon at {k}")
        used = set()
        for item in expert["frames"][k]:
            if not item["scores"]:
                continue
            index = lookup[poly(item["points"])]
            obj = original[index]
            if index in used or set(item["scores"]) != set(RAPTOR) or any(
                    not np.isclose(item["scores"][m], np.mean(item["views"][m], dtype=np.float32), rtol=0, atol=1e-7) for m in RAPTOR):
                raise ValueError(f"Raptor TTA or crop identity mismatch on {k}[{index}]")
            used.add(index)
            hot = obj["label"] == "hotspot"
            lock = hot and categorize("hotspot", obj["reason"]) in RARE
            if lock:
                rare_text[k, index] = obj["reason"]
            rows.append((k, index))
            frame_ids.append(k)
            probs.append(np.mean([item["scores"][m] for m in RAPTOR]))
            incumbent.append(hot)
            rare.append(lock)
        if used != set(range(len(original))):
            raise ValueError(f"Scored panels and v77 rows differ in {k}")
    incumbent, rare = np.asarray(incumbent), np.asarray(rare)
    if (len(rows), incumbent.sum(), rare.sum()) != (16441, 1264, 738):
        raise ValueError(f"Unexpected target quota or rare coverage: {len(rows)}, {incumbent.sum()}, {rare.sum()}")
    probabilities = predict(head, columns(frame_ids, probs))
    keep = rare.copy()
    available = np.flatnonzero(~rare)
    order = available[np.argsort(-probabilities[available], kind="stable")]
    keep[order[:1264 - int(rare.sum())]] = True
    sentences = best_sentences(read(args.matrix)["matrix"])
    adopted, dropped = defaultdict(list), []
    for n, (k, i) in enumerate(rows):
        if incumbent[n] and not keep[n]:
            dropped.append((k, i))
            payload[k][i] = {"label": "solar_panel", "points": payload[k][i]["points"]}
        elif keep[n] and not incumbent[n]:
            adopted[k].append(i)
    for k, indices in adopted.items():
        image = cv2.imread(str(args.images / k))
        if image is None:
            raise FileNotFoundError(args.images / k)
        feats = module_features(ir_to_gray(image), [payload[k][i]["points"] for i in indices])
        eo = any(obj["label"] == "crack" for obj in payload[k.replace("/IR/", "/EO/")])
        for i, row in zip(indices, feats, strict=True):
            payload[k][i] = dict(payload[k][i], label="hotspot", reason=sentences[cause(*row[2:5], eo)])
    if any(payload[k][i]["label"] != "hotspot" or payload[k][i]["reason"] != text for (k,i),text in rare_text.items()):
        raise ValueError("A protected rare reason or label changed")
    if any(json.dumps(payload[k], ensure_ascii=False, allow_nan=False).encode() != data for k,data in protected_frames.items()):
        raise ValueError("A grayscale or EO frame differs byte-for-byte")
    gray_count = sum(obj["label"] == "hotspot" for k in keys if k not in set(palette) for obj in payload[k])
    palette_count = sum(obj["label"] == "hotspot" for k in palette for obj in payload[k])
    if palette_count != 1264 or sum(map(len,adopted.values())) != len(dropped):
        raise ValueError("Result does not preserve the required palette count")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8", newline="") as stream:
        json.dump(payload, stream, ensure_ascii=False, allow_nan=False)
    report = {"output": str(args.out.resolve()), "sha256": digest(args.out), "method": "external Raptor seeds 0-2 mean with photo-relative single-expert logistic head",
              "columns": ["external ensemble logit", "logit minus the photograph median"], "deployment_head": head,
              "external_oof_four_photo_folds_auto_count": oof, "external_oof_fixed_reference_rate": controls["cameras"]["palette"]["metrics"]["expert_only_fixed_count"],
              "external_calibration": {"photographs": 17, "modules": 1362, "positives": 64},
              "protected_v77_rare_count_by_reason": dict(Counter(categorize("hotspot", t) for t in rare_text.values())),
              "protected_rarities": len(rare_text), "other_slots": 526, "palette_frames": len(palette), "gray_frames_unchanged": 496,
              "eo_frames_unchanged": len(payload)-len(keys), "palette_module_count": len(rows), "palette_hotspots": palette_count, "gray_hotspots": gray_count,
              "promoted": sum(map(len, adopted.values())), "demoted": len(dropped),
              "weights": {m:{"sha256":expert["models"][m]["sha256"],"path":expert["models"][m]["checkpoint"]} for m in RAPTOR},
              "inputs_sha256": {k:digest(getattr(args,k)) for k in ("reference","controls","calibration","expert","clusters","matrix")},
              "command": sys.argv, "source_sha256": digest(Path(__file__)), "seeds": [0,1,2]}
    with manifest.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
