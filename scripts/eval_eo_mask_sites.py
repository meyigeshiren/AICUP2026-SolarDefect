"""Compare the EO mask refinement on each site excluded from its teacher's training."""
import argparse
from collections import Counter
import json
from pathlib import Path

from diag_common import frame_id, load_groups, load_train_gt, per_group_stats
from score_ir_detector_crops import digest


def training_truth(args):
    split = json.loads(args.split.read_bytes())
    sites = set(split["val_groups"])
    if split["evaluation_is_training_data"] or not sites or sites & set(split["train_groups"]):
        raise ValueError("Invalid held-out mask teacher split")
    frames = {f for f, site in load_groups(args.groups).items() if site in sites}
    truth = load_train_gt("EO", frames, root=args.train_root)
    if {frame_id(key) for key in truth} != frames:
        raise ValueError("Some requested EO training labels are missing")
    return truth


def compare(args):
    truth, base, refined = [json.loads(path.read_bytes()) for path in (args.gt, args.base, args.refined)]
    if not set(truth) or not set(truth) == set(base) == set(refined):
        raise ValueError("Ground truth, original and refined EO images must align")
    groups = load_groups(args.groups)
    changes = Counter()
    image_counts = Counter()
    for key, before in base.items():
        site = groups[frame_id(key)]
        image_counts[site] += 1
        for old, new in zip(before, refined[key], strict=True):
            if {k: v for k, v in old.items() if k != "points"} != {k: v for k, v in new.items() if k != "points"}:
                raise ValueError(f"Class or metadata changed in {key}")
            if old["points"] != new["points"]:
                changes[(site, old["label"])] += 1
    classes = ("solar_panel", "crack")
    return {"input_sha256": {key: digest(getattr(args, key)) for key in ("gt", "base", "refined", "groups")},
            "images": dict(image_counts),
            "changed": {site: {c: changes[(site, c)] for c in classes} for site in image_counts},
            "before": per_group_stats(truth, base, groups, classes),
            "after": per_group_stats(truth, refined, groups, classes)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    prepare = sub.add_parser("prepare")
    evaluate = sub.add_parser("compare")
    for command, names in ((prepare, ("groups", "split", "train-root", "out")),
                           (evaluate, ("groups", "gt", "base", "refined", "out"))):
        for name in names:
            command.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a fresh output path")
    result = training_truth(args) if args.action == "prepare" else compare(args)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2 if args.action == "compare" else None, allow_nan=False)
    print(args.out, digest(args.out), flush=True)


if __name__ == "__main__":
    main()
