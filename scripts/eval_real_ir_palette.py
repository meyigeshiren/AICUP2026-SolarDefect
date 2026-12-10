"""Evaluate the production hotspot ranking and a Raptor-trained ensemble on real labeled thermal cameras."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score

from score_ir_detector_crops import crop_views, digest


def ranking_calls(legacy, external, positive_rate):
    legacy, external = np.asarray(legacy), np.asarray(external)
    if legacy.ndim != 1 or legacy.shape != external.shape or not 0 <= positive_rate <= 1:
        raise ValueError("Expected equal one-dimensional scores and a positive rate in [0, 1]")
    old_rank, expert_rank = rankdata(legacy), rankdata(external)
    variants = {"v70_rank": legacy, "raptor_rank": external, "blend_3_to_1": 3 * old_rank + expert_rank,
                "blend_1_to_1": old_rank + expert_rank}
    k = round(len(legacy) * positive_rate)
    result = {}
    for name, scores in variants.items():
        selected = np.zeros(len(legacy), dtype=bool)
        selected[np.argsort(-scores, kind="stable")[:k]] = True
        result[name] = (scores, selected)
    return result


def summarize(rows, rate):
    labels, legacy, external = np.concatenate([r for r in rows]).T
    labels = labels.astype(bool)
    results = {}
    for name, (scores, calls) in ranking_calls(legacy, external, rate).items():
        tp = int((labels & calls).sum())
        results[name] = {"AP": float(average_precision_score(labels, scores)), "count": int(calls.sum()), "tp": tp,
                         "fp": int(calls.sum()) - tp, "fn": int(labels.sum()) - tp,
                         "F1_at_fixed_rate": 2 * tp / max(1, int(calls.sum() + labels.sum()))}
    return results


def camera_scores(directory, models):
    result = {}
    for path in sorted((directory / "annotations").glob("*.json")):
        items = json.loads(path.read_bytes())["instances"]
        if not items:
            continue
        image = cv2.imread(str(directory / "images" / f"{path.stem}.jpg"))
        if image is None or any(type(obj["defected_module"]) is not bool for obj in items):
            raise ValueError(f"Missing image or non-boolean external target at {path.stem}")
        polygons = [[[p["x"], p["y"]] for p in obj["corners"]] for obj in items]
        scores = {name: [] for name in models}
        for start in range(0, len(polygons), 16):
            for name, views in crop_views(image, polygons[start:start + 16], models):
                scores[name].extend(views.mean(axis=1).tolist())
        legacy = np.mean([p for name, p in scores.items() if not name.startswith("raptor")], axis=0)
        external = np.mean([p for name, p in scores.items() if name.startswith("raptor")], axis=0)
        result[path.stem] = np.column_stack(([obj["defected_module"] for obj in items], legacy, external))
    if not result:
        raise ValueError(f"No annotated modules under {directory}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "legacy", "raptor", "views", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new report path")
    import torch
    from infer import ModuleClassifier
    if not torch.cuda.is_available():
        raise RuntimeError("Use the lab GPU")
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    production = json.loads(args.views.read_bytes())["models"]
    inputs = {name: args.legacy / name / "IR_all.pt" for name in ("tiny0", "tiny1", "tiny2", "small0", "small1")}
    inputs.update({f"raptor{i}": args.raptor / f"seed{i}" / "IR_all.pt" for i in range(3)})
    weights = {name: digest(path) for name, path in inputs.items()}
    for name, sha in weights.items():
        if not name.startswith("raptor") and production[name]["sha256"] != sha:
            raise ValueError(f"Production model digest differs for {name}")
    models = {name: ModuleClassifier(path, "IR") for name, path in inputs.items()}
    if any(m.frame_relative or m.classes != ["normal", "hotspot"] for m in models.values()):
        raise ValueError("Expected binary absolute-input models")
    report = {"model_sha256": weights, "cameras": {}}
    for subset, rate in (("dataset_2", 1264 / 16447), ("dataset_1", 143 / 11791)):
        data = camera_scores(args.data / subset, models)
        rows = list(data.values())
        metrics = summarize(rows, rate)
        rng = np.random.default_rng(0)
        gains = {k: [] for k in metrics if k != "v70_rank"}
        for _ in range(500):
            sample = [rows[i] for i in rng.integers(len(rows), size=len(rows))]
            y, old, expert = np.concatenate(sample).T
            picks = ranking_calls(old, expert, rate)
            base = int((picks["v70_rank"][1] & y.astype(bool)).sum())
            for name in gains:
                calls = picks[name][1]
                hits = int((calls & y.astype(bool)).sum())
                gains[name].append(2 * (hits - base) / max(1, int(calls.sum() + y.sum())))
        report["cameras"][subset] = {"images": len(rows), "modules": sum(map(len, rows)),
            "external_positive": int(sum(r[:, 0].sum() for r in rows)), "positive_rate_used": rate,
            "metrics": metrics, "paired_frame_bootstrap_5_50_95_F1_change": {
                n: np.quantile(v, [.05, .5, .95]).tolist() for n, v in gains.items()}}
        print(subset, json.dumps(metrics), flush=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
