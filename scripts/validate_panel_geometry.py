"""Replay reported held-out panel TIoU using official training annotations and stored predictions."""
import argparse
import csv
import json
from pathlib import Path

from panel_mask_fusion import geometry_metrics
from panel_selftrain import SIZES, read_json
from panel_teacher import sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--mod", required=True, choices=tuple(SIZES))
    parser.add_argument("--holdout", required=True)
    parser.add_argument("--prediction", required=True, action="append", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    labels = args.data / "9_16_train_set/train" / args.mod / "label"
    with (args.data / "supplement/SolarDefectDataset_supplement/train_groups.csv").open(
            encoding="utf-8-sig", newline="") as stream:
        held = sorted(row["frame_id"] for row in csv.DictReader(stream) if row["group"] == args.holdout)
    if not held:
        raise ValueError(f"Unknown group {args.holdout}")
    truth = {f"test/{args.mod}/image/{stem}.jpg": read_json(labels / (stem + ".json"))["shapes"] for stem in held}
    output = {"holdout": args.holdout, "mod": args.mod, "frames": len(held), "runs": {}}
    for path in args.prediction:
        archive = read_json(path)
        if not set(truth) <= archive.keys():
            raise ValueError(f"Missing held-out frames in {path}")
        pred = {k: archive[k] for k in truth}
        metrics = geometry_metrics(truth, pred)
        manifest = path.with_suffix(".manifest.json")
        digest = sha256(path)
        if manifest.exists():
            recorded = read_json(manifest)
            reported = recorded["metrics"]["refined"]
            if (digest != recorded["output_sha256"]
                    or abs(metrics["all_module_F1_TIoU"] - reported["all_module_F1_TIoU"]) > 1e-10
                    or any(abs(val - reported["per_class"][c]) > 1e-10 for c, val in metrics["per_class"].items())):
                raise ValueError(f"Cannot reproduce recorded metrics or SHA for {path}")
        if path.name in output["runs"]:
            raise ValueError("Prediction filenames must be distinct")
        output["runs"][path.name] = {"sha256": digest, "metrics": metrics}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(output, stream, indent=2)
    print(json.dumps(output))


if __name__ == "__main__":
    main()
