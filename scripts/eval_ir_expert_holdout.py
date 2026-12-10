"""Compare the external-data expert to the five-model IR ranker on site-held-out detector polygons."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from sklearn.metrics import average_precision_score
import torch

from audit_ir_palette_route import LegacyPanels, class_metrics, legacy_scores
from diag_common import load_groups, load_train_gt
from eval_real_ir_palette import ranking_calls
from evaluate import match, to_poly
from infer import ModuleClassifier
from ir_context import PALETTE_NAMES
from score_ir_context import expanded
from score_ir_detector_crops import digest
from train_cls_v2 import Frames, prediction_rows


def load_member(path, train_sites, external_seed=None):
    checkpoint = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    config = checkpoint["args"]
    if (set(checkpoint["train_groups"]) != train_sites or checkpoint["epoch"] != 12 or
            checkpoint["classes"] != ["normal", "hotspot"] or config["input_mode"] != "absolute"):
        raise ValueError(f"Different training split, epoch or input representation in {path}")
    if external_seed is not None and (config["seed"] != external_seed or config["extra_per_epoch"] != 2000 or
                     Path(config["extra_index"]).parent.name != "IR_ext"):
        raise ValueError(f"Expected the held-out Raptor-training recipe at {path}")
    return ModuleClassifier(path, "IR").model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", required=True)
    for name in ("raw", "groups", "train-root", "legacy", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--expert", type=Path, nargs="+", required=True, help="One checkpoint per seed in order from zero")
    parser.add_argument("--expert-val-groups", nargs="+", help="Exact excluded groups of an archived multi-site holdout")
    parser.add_argument("--camera-fit", type=Path, help="Apply calibration learned from separate, labeled real cameras")
    parser.add_argument("--renders", nargs="+", choices=("native", *PALETTE_NAMES), default=("native", *PALETTE_NAMES))
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a fresh report path")
    if not torch.cuda.is_available():
        raise RuntimeError("Run on the lab GPU")
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    groups = load_groups(args.groups)
    if args.site not in set(groups.values()):
        raise ValueError(f"Unknown site {args.site}")
    other_sites = set(groups.values()) - {args.site}
    expert_val = set(args.expert_val_groups or [args.site])
    if args.site not in expert_val or not expert_val <= set(groups.values()):
        raise ValueError("The external model must exclude the evaluated site")
    gt = load_train_gt("IR", {k for k, g in groups.items() if g == args.site}, args.train_root)
    raw = expanded(json.loads(args.raw.read_bytes()), .5)
    raw = {k: v for k, v in raw.items() if "/IR/" in k}
    prior = json.loads(args.legacy.read_bytes())
    if raw.keys() != gt.keys() or prior["raw_sha256"] != digest(args.raw):
        raise ValueError("The detector, held-out truth and previous scores disagree")
    frames = Frames()
    rows = prediction_rows(frames, raw, args.train_root / "IR" / "image")
    indexed = [(r["key"], r["index"], raw[r["key"]][r["index"]]) for r in rows]
    matched = set()
    for key, objs in raw.items():
        truth = [to_poly(o["points"]) for o in gt[key] if o["label"] == "hotspot"]
        matched.update((key, i) for _, i in match(truth, [to_poly(o["points"]) for o in objs]))
    labels = np.array([(key, i) in matched for key, i, _ in indexed])
    if not labels.any() or labels.all():
        raise ValueError("Expected matched detector positives and negatives")
    models, hashes = [], {}
    for name in ("tiny0", "tiny1", "tiny2", "small0", "small1"):
        member = prior["models"][name]
        path = Path(member["checkpoint"])
        hashes[name] = digest(path)
        if hashes[name] != member["sha256"]:
            raise ValueError(f"Weight digest differs for {name}")
        models.append(load_member(path, other_sites))
    experts = []
    for seed, path in enumerate(args.expert):
        experts.append(load_member(path, set(groups.values()) - expert_val, external_seed=seed))
        hashes[f"raptor{seed}"] = digest(path)
    report = {"site": args.site, "weights": hashes, "raw_sha256": prior["raw_sha256"],
              "groups_sha256": digest(args.groups), "expert_val_groups": sorted(expert_val),
              "modules": len(rows), "matched": int(labels.sum()), "palettes": {}}
    calibrated = json.loads(args.camera_fit.read_bytes())["cameras"] if args.camera_fit else {}
    if calibrated:
        report["camera_fit_sha256"] = digest(args.camera_fit)
    for palette in args.renders:
        dataset = LegacyPanels(frames, rows, palette)
        old = legacy_scores(models, dataset, 32, 4)
        new = legacy_scores(experts, dataset, 32, 4)
        if not np.isfinite(old).all() or not np.isfinite(new).all():
            raise ValueError("Nonfinite crop scores")
        rate = 143 / 11791 if palette == "native" else 1264 / 16447
        methods = ranking_calls(old, new, rate)
        if calibrated:
            from fit_ir_camera_fusion import features, predict
            from eval_ir_detected_cutpoints import top_count
            x = features([k for k, _, _ in indexed], old, new)
            for camera, entry in calibrated.items():
                head = entry["deployment_head"]
                prob = predict(head, x)
                methods[camera+"_fit_fixed"] = (prob, top_count(prob, round(len(prob)*rate)))
                methods[camera+"_fit_auto"] = (prob, prob >= head["threshold"])
        report["palettes"][palette] = {name: dict(class_metrics(gt, indexed, calls),
            AP=float(average_precision_score(labels, values)), added=int((calls & ~methods["v70_rank"][1]).sum()))
            for name, (values, calls) in methods.items()}
        print(palette, {n: round(v["F1_TIoU"], 5) for n, v in report["palettes"][palette].items()}, flush=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
