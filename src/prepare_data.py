"""Convert labelme annotations to YOLO-seg datasets (one per modality) with a group-based split.

Also writes val ground truth in submission format (val_gt.json) for src/evaluate.py.
"""
import argparse
import csv
import json
import os
import shutil
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from crops import polygon_points
from irnorm import ir_to_gray

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
TRAIN = DATA / "9_16_train_set" / "train"
GROUPS = DATA / "supplement" / "SolarDefectDataset_supplement" / "train_groups.csv"
NAMES = {"EO": ["solar_panel", "crack"], "IR": ["solar_panel", "hotspot"]}
VAL_GROUPS = {"G01", "G03", "G09", "G12"}
VAL_FRAMES = None  # optional set of frame ids overriding the group split (within-group holdout)
PALETTES = [cv2.COLORMAP_INFERNO, cv2.COLORMAP_MAGMA, cv2.COLORMAP_HOT, cv2.COLORMAP_PLASMA]
rng = np.random.default_rng(0)


def link(src, dst):
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy(src, dst)


def yolo_segment(cls, points, width, height):
    coords = " ".join(f"{min(max(x / width, 0), 1):.6f} {min(max(y / height, 0), 1):.6f}"
                      for x, y in polygon_points(points))
    return f"{cls} {coords}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "work" / "yolo"))
    ap.add_argument("--all", action="store_true", help="put every image in train (final model)")
    ap.add_argument("--val-groups", default=",".join(sorted(VAL_GROUPS)))
    a = ap.parse_args()
    groups = {r["frame_id"]: r["group"] for r in csv.DictReader(open(GROUPS))}
    val_groups = set(filter(None, a.val_groups.split(",")))
    if not val_groups or not val_groups <= set(groups.values()):
        raise ValueError("Invalid validation groups")
    out = Path(a.out)
    if any(out.glob("*/train/labels/*.txt")) or any(out.glob("*/val/labels/*.txt")):
        raise ValueError("Output already contains a prepared split; use a new --out directory.")
    val_gt = {}
    split_frames = {"train": set(), "val": set()}
    counts = {m: {s: Counter() for s in ["train", "val"]} for m in NAMES}
    for mod, names in NAMES.items():
        for split in ["train", "val"]:
            (out / mod / split / "images").mkdir(parents=True, exist_ok=True)
            (out / mod / split / "labels").mkdir(parents=True, exist_ok=True)
        for js in sorted((TRAIN / mod / "label").glob("*.json")):
            fid = js.stem
            is_val = fid in VAL_FRAMES if VAL_FRAMES is not None else groups[fid] in val_groups
            split = "val" if is_val and not a.all else "train"
            split_frames[split].add(fid)
            d = json.load(open(js, encoding="utf-8"))
            w, h = d["imageWidth"], d["imageHeight"]
            lines = []
            for s in d["shapes"]:
                cls = names.index(s["label"])
                counts[mod][split][s["label"]] += 1
                lines.append(yolo_segment(cls, s["points"], w, h))
            (out / mod / split / "labels" / f"{fid}.txt").write_text("\n".join(lines))
            src = TRAIN / mod / "image" / f"{fid}.jpg"
            dst = out / mod / split / "images" / f"{fid}.jpg"
            if mod == "EO":
                link(src, dst)
            else:
                img = cv2.imread(str(src))
                cv2.imwrite(str(dst), ir_to_gray(img))
                if split == "train":
                    # ~29% of test IR frames use a pseudo-colour palette: simulate palette -> gray
                    fake = cv2.applyColorMap(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), int(rng.choice(PALETTES)))
                    fake[img.max(axis=2) <= 8] = 0
                    cv2.imwrite(str(dst.with_name(f"{fid}_cm.jpg")), ir_to_gray(fake))
                    (out / mod / split / "labels" / f"{fid}_cm.txt").write_text("\n".join(lines))
            if split == "val":
                val_gt[f"test/{mod}/image/{fid}.jpg"] = [
                    {"label": s["label"], "points": s["points"], "reason": s.get("reason")} for s in d["shapes"]]
        val_dir = "train/images" if a.all else "val/images"
        yaml = f"path: {(out / mod).as_posix()}\ntrain: train/images\nval: {val_dir}\nnames:\n"
        yaml += "".join(f"  {i}: {n}\n" for i, n in enumerate(names))
        (out / f"{mod}.yaml").write_text(yaml)
    json.dump(val_gt, open(out / "val_gt.json", "w", encoding="utf-8"), ensure_ascii=False)
    manifest = {"all_training": a.all, "within_group_holdout": VAL_FRAMES is not None and not a.all,
                "train_groups": sorted({groups[f] for f in split_frames["train"]}),
                "val_groups": sorted({groups[f] for f in split_frames["val"]}),
                "frames": {s: sorted(v) for s, v in split_frames.items()},
                "original_object_counts": counts,
                "evaluation_is_training_data": a.all}
    if not a.all:
        assert not split_frames["train"] & split_frames["val"]
        if VAL_FRAMES is None:  # group holdout; a within-group frame holdout shares groups by design
            assert not set(manifest["train_groups"]) & set(manifest["val_groups"])
    (out / "split_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("val images:", len(val_gt))


if __name__ == "__main__":
    main()
