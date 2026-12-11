"""Score actual IR detector polygons with named binary classifiers using deployment flip TTA."""
import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from expand_ir_polygons import expand


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def crop_views(image, polygons, models):
    """Run the two deployment views separately. Every absolute IR model uses the same crops."""
    import torch
    from crops import warp_module
    from train_cls import preprocess

    device = next(iter(models.values())).device
    inputs = torch.stack([preprocess(warp_module(image, points, "IR"), "IR", None) for points in polygons]).to(device)
    flipped = inputs.flip(3)
    with torch.no_grad():
        for name, classifier in models.items():
            original = classifier.model(inputs).float().softmax(1)[:, 1]
            mirrored = classifier.model(flipped).float().softmax(1)[:, 1]
            yield name, torch.stack((original, mirrored), dim=1).cpu().numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", required=True, type=Path)
    parser.add_argument("--images", required=True, type=Path, help="IR/image directory")
    parser.add_argument("--model", nargs=2, metavar=("NAME", "CHECKPOINT"), action="append", required=True)
    parser.add_argument("--held-out", help="require this site to be absent from each model's labeled training groups")
    parser.add_argument("--expand-px", type=float, default=0.0, help="use 0.5 for raw folds, 0 for expanded submissions")
    parser.add_argument("--save-views", action="store_true", help="retain individual original and horizontal-flip probabilities")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)

    import torch
    from infer import ModuleClassifier
    if not torch.cuda.is_available():
        raise RuntimeError("Run model scoring on the lab GPU")
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    models, weights = {}, {}
    for name, filename in args.model:
        path = Path(filename)
        checkpoint = torch.load(path, map_location="cpu", mmap=True)
        train_groups = checkpoint.get("train_groups")
        recipe = checkpoint.get("args", {})
        provenance = {"epoch": checkpoint.get("epoch"), "seed": recipe.get("seed"), "backbone": recipe.get("backbone"),
                      "extra_index": recipe.get("extra_index"), "mmd_weight": recipe.get("mmd_weight") or 0.0}
        del checkpoint
        if args.held_out and (not train_groups or args.held_out in train_groups):
            raise ValueError(f"Cannot verify held-out group {args.held_out} for {path}")
        model = ModuleClassifier(path, "IR")
        if name in models or model.frame_relative or model.classes != ["normal", "hotspot"]:
            raise ValueError(f"Expected distinct names and absolute binary IR models: {name}")
        models[name] = model
        weights[name] = {"sha256": digest(path), "checkpoint": str(path), "train_groups": train_groups}
        if args.save_views:
            weights[name].update(provenance)

    raw = json.loads(args.raw.read_bytes())
    keys = sorted(key for key in raw if "/IR/" in key)
    if not keys:
        raise ValueError("No IR frames in detector output")
    frames = {}
    count = 0
    for n, key in enumerate(keys, start=1):
        path = args.images / Path(key).name
        image = cv2.imread(str(path))
        if image is None:
            raise FileNotFoundError(path)
        records, valid, polygons = [], [], []
        for obj in raw[key]:
            points = obj["points"]
            if len(points) == 2:
                (x1, y1), (x2, y2) = points
                points = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
            if args.expand_px and len(points) >= 3:
                points = expand(points, args.expand_px) or points
            if len(points) >= 3 and cv2.contourArea(np.float32(points)) > 1:
                valid.append(len(records))
                polygons.append(points)
            records.append({"points": points, "scores": {}})
        for start in range(0, len(valid), 32):
            indices = valid[start:start + 32]
            batch = polygons[start:start + 32]
            if args.save_views:
                for name, values in crop_views(image, batch, models):
                    if not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
                        raise ValueError(f"Invalid {name} view probabilities in {key}")
                    for i, views, score in zip(indices, values, values.mean(axis=1), strict=True):
                        records[i].setdefault("views", {})[name] = views.tolist()
                        records[i]["scores"][name] = float(score)
                continue
            for name, model in models.items():
                scores = model(image, batch)[:, 1]
                if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
                    raise ValueError(f"Invalid {name} probabilities in {key}")
                for i, score in zip(indices, scores, strict=True):
                    records[i]["scores"][name] = float(score)
        frames[key] = records
        count += len(valid)
        if n % 50 == 0 or n == len(keys):
            print(f"{n}/{len(keys)} frames, {count} crops", flush=True)
    result = {"raw_sha256": digest(args.raw), "models": weights, "held_out": args.held_out,
              "expand_px": args.expand_px, "frames": frames}
    if args.save_views:
        result["view_order"] = ["original", "horizontal_flip"]
    fd, partial_name = tempfile.mkstemp(dir=args.out.parent, prefix=args.out.name + ".")
    partial = Path(partial_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(result, stream, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        os.link(partial, args.out)
    finally:
        partial.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
