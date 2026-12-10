"""Replay multi-palette and cross-backbone IR rankings from cached out-of-fold annotation crops."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score

from score_ir_detector_crops import digest


PALETTES = ("native", "ironbow", "inferno", "hot", "jet", "plasma", "turbo")


def summarize(values, causes, count):
    if len(values) != len(causes) or not np.isfinite(values).all() or not 0 <= count <= len(values):
        raise ValueError("Invalid scores or count")
    called = np.zeros(len(values), dtype=bool)
    called[np.argsort(-values, kind="stable")[:count]] = True
    positive = causes != "normal"
    tp = int((called & positive).sum())
    return {"AP": float(average_precision_score(positive, values)), "pred": count, "tp": tp,
            "fp": count - tp, "fn": int(positive.sum()) - tp, "crop_F1": 2 * tp / (count + int(positive.sum())),
            "cause_hits": {c: int((called & (causes == c)).sum()) for c in np.unique(causes[positive])}}


def evaluate_site(args, site, count, switched):
    ids, causes, per_arch, source = None, None, {}, {}
    for arm in ("cxl", "dino"):
        model = args.context / f"{site.lower()}_{arm}_s0"
        run = json.loads((model / "run.json").read_bytes())
        if run["args"]["holdout"] != site or site in run["train_groups"] or run["args"]["seed"] != 0:
            raise ValueError(f"Invalid held-out input {model}")
        views = []
        for palette in PALETTES:
            path = model / f"validation_{palette}.npz"
            source[f"{arm}_{palette}"] = digest(path)
            with np.load(path, allow_pickle=False) as data:
                keys = list(zip(data["frame"], data["index"], strict=True))
                if ids is None:
                    ids, causes = keys, data["cause"]
                    if len(set(ids)) != len(ids):
                        raise ValueError("Duplicated annotation object")
                if keys != ids or not np.array_equal(data["cause"], causes):
                    raise ValueError(f"Mismatched crop identities in {path}")
                views.append(data["score"])
        per_arch[arm] = np.stack(views)
    reference = []
    with args.legacy_index.open(encoding="utf-8-sig", newline="") as stream:
        crop_ids = [(r["fid"], int(Path(r["path"]).stem.rsplit("_", 1)[1]))
                    for r in csv.DictReader(stream) if r["group"] == site]
    if crop_ids != [(Path(key).stem, i) for key, i in ids]:
        raise ValueError(f"Legacy crop index and context crop order differ for {site}")
    for branch in ("fix1/mmd_w0.01_pseudo", "small/mmd_pseudo"):
        path = args.legacy / branch / site / "IR_val_latest.npz"
        source[branch] = digest(path)
        with np.load(path, allow_pickle=False) as data:
            frames = [Path(k).stem for k, _ in ids]
            if (not np.array_equal(frames, data["frames"]) or not np.array_equal(data["labels"], causes != "normal") or
                    set(data["groups"]) != {site}):
                raise ValueError(f"Old and new crops differ for {site}")
            reference.append(data["probabilities"][:, 1].astype(float))
    old = np.mean(reference, axis=0)
    ranks = {arm: np.mean([rankdata(view) for view in views], axis=0) for arm, views in per_arch.items()}
    joint = (ranks["cxl"] + ranks["dino"]) / 2
    methods = {"tiny_small_native": old, "cxl_native": per_arch["cxl"][0], "dino_native": per_arch["dino"][0],
               "cxl_seven_ranks": ranks["cxl"], "dino_seven_ranks": ranks["dino"], "both_seven_ranks": joint,
               "legacy_plus_multiview_3_to_1": 3 * rankdata(old) + rankdata(joint)}
    methods["existing_switch_routed"] = joint if switched else methods["legacy_plus_multiview_3_to_1"]
    return {"modules": len(causes), "positives": int((causes != "normal").sum()), "input_sha256": source,
            "majority_switched": switched,
            "methods": {name: summarize(values, causes, count) for name, values in methods.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("context", "legacy", "legacy-index", "counts", "routes", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new report path")
    prior = json.loads(args.counts.read_bytes())
    decisions = json.loads(args.routes.read_bytes())["decisions"]
    report = {"counts_sha256": digest(args.counts), "routes_sha256": digest(args.routes),
              "crop_index_sha256": digest(args.legacy_index), "palettes": PALETTES, "sites": {}}
    for site in ("G01", "G04"):
        count = prior["by_site"][site]["majority"]["v76"]["pred"]
        switched = sum(row["switches"]["peers_with_base"] for row in decisions[site].values()) >= 2
        report["sites"][site] = evaluate_site(args, site, count, switched)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    for site, result in report["sites"].items():
        print(site, {m: (round(v["AP"], 4), round(v["crop_F1"], 4)) for m, v in result["methods"].items()})


if __name__ == "__main__":
    main()
