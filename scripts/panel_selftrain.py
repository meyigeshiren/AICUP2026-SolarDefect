"""Prepare and train one-class panel segmenters from official labels and registered test views."""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from shapely.geometry import Polygon, box
from shapely.strtree import STRtree

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from panel_teacher import sha256
from prepare_data import link
from rootcause import CATEGORIES, categorize

SIZES = {"IR": (640, 512), "EO": (1920, 1080)}
PALETTES = [cv2.COLORMAP_INFERNO, cv2.COLORMAP_HOT, cv2.COLORMAP_JET,
            cv2.COLORMAP_PLASMA, cv2.COLORMAP_TURBO]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def polygon(points):
    points = np.array(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
        return None
    if len(points) == 2:
        shape = box(*points.min(axis=0), *points.max(axis=0))
    elif len(points) > 2:
        shape = Polygon(points)
    else:
        return None
    return shape if shape.is_valid and shape.area > 1 else None


def stable_links(raw, pairs, mod, confidence, min_iou):
    """One-to-one mutual matches, with registered views and no duplicate-frame tracks."""
    frame = box(0, 0, *SIZES[mod])
    shapes, trees = {}, {}
    for name, objects in raw.items():
        candidates = []
        for i, obj in enumerate(objects):
            shape = polygon(obj["points"])
            if obj["score"] >= confidence and shape is not None:
                candidates.append((i, shape))
        shapes[name] = candidates
        trees[name] = STRtree([shape for _, shape in candidates])
    graph = defaultdict(set)
    for pair in pairs:
        left, right = pair["a"], pair["b"]
        matrix = pair.get("H" if mod == "IR" else "H_eo")
        if matrix is None or pair["eo_inliers"] < 100 or (mod == "IR" and pair["ir_inliers"] < 25):
            continue
        if left == right or left not in shapes or right not in shapes:
            continue
        h = np.asarray(matrix, dtype=float)
        if h.shape != (3, 3) or not np.isfinite(h).all() or abs(np.linalg.det(h)) < 1e-12:
            continue
        links = []
        for i, shape in shapes[left]:
            coords = np.asarray(shape.exterior.coords[:-1], dtype=np.float32)
            mapped = polygon(cv2.perspectiveTransform(coords.reshape(-1, 1, 2), h).reshape(-1, 2))
            if mapped is None or not frame.covers(mapped):
                continue
            for k in trees[right].query(mapped):
                j, peer = shapes[right][k]
                shared = mapped.intersection(peer).area
                if shared / (mapped.area + peer.area - shared) >= min_iou:
                    links.append((i, j))
        left_counts, right_counts = Counter(i for i, _ in links), Counter(j for _, j in links)
        for i, j in links:
            if left_counts[i] == right_counts[j] == 1:
                a, b = (left, i), (right, j)
                graph[a].add(b)
                graph[b].add(a)
    trusted = defaultdict(set)
    remaining = set(graph)
    counts = Counter()
    while remaining:
        queue = [remaining.pop()]
        component = set(queue)
        while queue:
            new = graph[queue.pop()] & remaining
            component.update(new)
            remaining.difference_update(new)
            queue.extend(new)
        if len({name for name, _ in component}) != len(component):
            counts["ambiguous_tracks"] += 1
            continue
        for name, i in component:
            trusted[name].add(i)
        counts["valid_tracks"] += 1
        counts["supported_views"] += len(component)
    return trusted, counts


def trustworthy_crop(objects, trusted, size):
    """Find a crop that does not turn other teacher proposals into unlabeled background."""
    width, height = size
    valid = {i: polygon(row["points"]) for i, row in enumerate(objects)}
    known = [valid[i] for i in sorted(trusted) if valid[i] is not None]
    unknown = [p for i, p in valid.items() if i not in trusted and p is not None]
    if not known:
        return None
    if not unknown:
        return (0, 0, width, height), known
    unknown_tree = STRtree(unknown)
    known_tree = STRtree(known)
    best, best_score = None, (0, 0)
    for center in known:
        x0, y0, x1, y1 = center.bounds
        for side in (4, 2, 1.2):
            dx, dy = (x1 - x0) * (side - 1) / 2, (y1 - y0) * (side - 1) / 2
            bounds = (max(0, int(x0 - dx)), max(0, int(y0 - dy)),
                      min(width, int(np.ceil(x1 + dx))), min(height, int(np.ceil(y1 + dy))))
            tile = box(*bounds)
            if any(tile.intersection(unknown[j]).area > 1 for j in unknown_tree.query(tile)):
                continue
            clips = [tile.intersection(known[j]) for j in sorted(known_tree.query(tile))]
            labels = [p for p in clips if p.geom_type == "Polygon" and p.area > 1]
            score = (sum(p.area for p in labels), tile.area)
            if score > best_score:
                best, best_score = (bounds, labels), score
    return best


def label_line(points, size, origin=(0, 0)):
    xy = np.clip((np.asarray(points, dtype=float) - origin) / size, 0, 1)
    return "0 " + " ".join(f"{c:.7f}" for c in xy.ravel())


def labels(path, rows):
    path.write_text("\n".join(rows), encoding="utf-8")


def prepare(args):
    mod, data = args.mod, args.data.resolve()
    final = args.out.resolve()
    if final.exists():
        raise FileExistsError(final)
    if not 0 <= args.palette_probability <= 1 or not 0 < args.confidence <= 1 or not 0.5 <= args.min_iou <= 1:
        raise ValueError("Invalid augmentation probability, confidence or match IoU")
    supervised = read_json(args.teacher_split)
    if not supervised.get("train_groups") or args.holdout in supervised["train_groups"]:
        raise ValueError("Teacher trained on this held-out site or lacks supervised train_groups")
    raw_hash = sha256(args.teacher_raw)
    provenance = args.teacher_raw.with_suffix(".provenance.json")
    if provenance.is_file():
        record = read_json(provenance)
        if raw_hash != record["raw_sha256"] or sha256(args.teacher_split) != record["split_sha256"]:
            raise ValueError("Teacher provenance disagrees with source or declared split")
    group_csv = data / "supplement/SolarDefectDataset_supplement/train_groups.csv"
    with group_csv.open(encoding="utf-8-sig", newline="") as stream:
        groups = {row["frame_id"]: row["group"] for row in csv.DictReader(stream)}
    if args.holdout and args.holdout not in set(groups.values()):
        raise ValueError("Unknown holdout group")
    train_dir = data / "9_16_train_set/train" / mod
    test_dir = data / "9_30_test_set/test" / mod / "image"
    stored = read_json(args.teacher_raw)
    raw = {Path(key).name: rows for key, rows in stored.items() if key.startswith(f"test/{mod}/image/")}
    if not raw or set(raw) != {p.name for p in test_dir.glob("*.jpg")}:
        raise ValueError("Teacher outputs must cover all test frames in this modality")
    trusted, stats = stable_links(raw, read_json(args.pairs), mod, args.confidence, args.min_iou)
    final.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=final.name + "-", dir=final.parent) as tmpdir:
        out = Path(tmpdir) / "staged"
        counts = {"train": Counter(), "val": Counter()}
        causes = {"train": Counter(), "val": Counter()}
        frames = {"train": [], "val": []}
        gt = {}
        patch_labels = {}
        rng = np.random.default_rng(args.seed)
        for split in ("train", "val"):
            for part in ("images", "labels"):
                (out / part / split).mkdir(parents=True)
        for path in sorted((train_dir / "label").glob("*.json")):
            sample = read_json(path)
            split = "val" if groups[path.stem] == args.holdout else "train"
            dims = (sample["imageWidth"], sample["imageHeight"])
            rows = []
            for obj in sample["shapes"]:
                name = obj["label"]
                if name not in ("solar_panel", "hotspot" if mod == "IR" else "crack"):
                    raise ValueError(f"Unexpected label {name}")
                rows.append(label_line(obj["points"], dims))
                counts[split][name] += 1
                if name != "solar_panel":
                    causes[split][categorize(name, obj.get("reason", ""))] += 1
            frames[split].append(path.stem)
            image_path = train_dir / "image" / (path.stem + ".jpg")
            link(image_path, out / "images" / split / image_path.name)
            labels(out / "labels" / split / path.with_suffix(".txt").name, rows)
            if split == "val":
                gt[f"test/{mod}/image/{image_path.name}"] = [
                    {"label": s["label"], "points": s["points"]} for s in sample["shapes"]]
            elif mod == "IR" and rng.random() < args.palette_probability:
                image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
                color = cv2.applyColorMap(image, int(rng.choice(PALETTES)))
                color[image <= 8] = 0
                stem = path.stem + "_cm"
                if not cv2.imwrite(str(out / "images/train" / (stem + ".jpg")), color):
                    raise OSError(stem)
                labels(out / "labels/train" / (stem + ".txt"), rows)
                stats["augmented_frames"] += 1
        if not frames["train"] or (args.holdout and not frames["val"]):
            raise ValueError("Empty official train/validation split")
        for name in sorted(trusted):
            crop = trustworthy_crop(raw[name], trusted[name], SIZES[mod])
            if crop is None:
                continue
            (x0, y0, x1, y1), shapes = crop
            stem = "pseudo_" + Path(name).stem
            target = out / "images/train" / (stem + ".jpg")
            if (x0, y0, x1, y1) == (0, 0, *SIZES[mod]):
                link(test_dir / name, target)
            else:
                img = cv2.imread(str(test_dir / name))
                if img is None or (img.shape[1], img.shape[0]) != SIZES[mod]:
                    raise ValueError(f"Unexpected frame size: {name}")
                if not cv2.imwrite(str(target), img[y0:y1, x0:x1]):
                    raise OSError(target)
            labels(out / "labels/train" / (stem + ".txt"),
                   [label_line(p.exterior.coords[:-1], (x1 - x0, y1 - y0), (x0, y0)) for p in shapes])
            stats["pseudo_tiles"] += 1
            stats["pseudo_labels"] += len(shapes)
            patch_labels[name] = {"bounds": [x0, y0, x1, y1], "labels": len(shapes)}
        if not stats["pseudo_tiles"]:
            raise ValueError("No trusted training regions. Check teacher, confidence and registered pairs.")
        import yaml
        yaml_path = {"path": str(final), "train": "images/train",
                     "val": "images/val" if args.holdout else "images/train", "names": {0: "solar_panel"}}
        (out / "dataset.yaml").write_text(yaml.safe_dump(yaml_path), encoding="utf-8")
        families = [c for c in CATEGORIES if c.startswith("H_" if mod == "IR" else "C_")]
        manifest = {"command": sys.argv, "mod": mod, "holdout": args.holdout,
                    "teacher_raw_sha256": raw_hash, "pairs_sha256": sha256(args.pairs),
                    "teacher_train_groups": supervised["train_groups"], "teacher_split_sha256": sha256(args.teacher_split),
                    "group_table_sha256": sha256(group_csv), "official_frames": frames, "original_objects": counts,
                    "inferred_official_causes": {k: {c: v[c] for c in families} for k, v in causes.items()},
                    "stats": stats, "pseudo_regions": patch_labels}
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        (out / "val_gt.json").write_text(json.dumps(gt), encoding="utf-8")
        out.rename(final)
    print(json.dumps({"out": str(final), "official_objects": counts, "stats": stats}), flush=True)


def train(args):
    import torch
    from ultralytics import YOLO

    if not torch.cuda.is_available():
        raise RuntimeError("A lab GPU is required")
    path, output = args.dataset.resolve(), args.out.resolve()
    manifest = read_json(path / "manifest.json")
    if not args.weights.is_file():
        raise FileNotFoundError(args.weights)
    if output.exists():
        raise FileExistsError(output)
    if args.imgsz % 32 or args.imgsz < 320 or min(args.epochs, args.batch) < 1:
        raise ValueError("Invalid resolution, epochs or batch size")
    output.mkdir(parents=True)
    recipe = {"command": sys.argv, "weights_sha256": sha256(args.weights),
              "manifest_sha256": sha256(path / "manifest.json"), "seed": args.seed,
              "device": torch.cuda.get_device_name(), "torch": torch.__version__}
    (output / "recipe.json").write_text(json.dumps(recipe, indent=2), encoding="utf-8")
    model = YOLO(str(args.weights))
    if args.resume:
        saved = model.ckpt.get("train_args", {})
        if (model.ckpt.get("epoch", -1) < 0 or saved.get("epochs") != args.epochs
                or saved.get("seed") != args.seed or Path(saved.get("data", "")).resolve() != path / "dataset.yaml"):
            raise ValueError("Resume requires an unfinished matching seed, epoch budget and dataset")
        model.train(resume=True, data=str(path / "dataset.yaml"), imgsz=args.imgsz, batch=args.batch,
                    workers=args.workers, cache=False, save_period=-1, save_dir=str(output / "student"),
                    device=0, plots=False)
        return
    model.train(
        data=str(path / "dataset.yaml"), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
        project=str(output), name="student", device=0, workers=args.workers, cache=False, save_period=-1,
        seed=args.seed, deterministic=True, optimizer="AdamW", lr0=0.001, patience=0, val=bool(manifest["holdout"]),
        amp=True, hsv_h=0, hsv_s=0.05, hsv_v=0.15, mosaic=0.25, close_mosaic=min(2, args.epochs - 1),
        scale=0.35, fliplr=0.5, flipud=0.5, degrees=7.5, plots=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--mod", choices=tuple(SIZES), required=True)
    for name in ("data", "teacher-raw", "teacher-split", "pairs", "out"):
        prep.add_argument("--" + name, required=True, type=Path)
    split = prep.add_mutually_exclusive_group(required=True)
    split.add_argument("--holdout", metavar="SITE")
    split.add_argument("--all", action="store_true", help="refit from all official training annotations")
    prep.add_argument("--confidence", type=float, default=0.85)
    prep.add_argument("--min-iou", type=float, default=0.75)
    prep.add_argument("--palette-probability", type=float, default=0.55)
    prep.add_argument("--seed", type=int, default=0)
    training = commands.add_parser("train")
    for name in ("dataset", "weights", "out"):
        training.add_argument("--" + name, type=Path, required=True)
    training.add_argument("--seed", type=int, default=0)
    training.add_argument("--imgsz", type=int, default=960)
    training.add_argument("--batch", type=int, default=2)
    training.add_argument("--epochs", type=int, default=12)
    training.add_argument("--resume", action="store_true", help="continue an incomplete student into a new --out directory")
    training.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args)
    else:
        train(args)


if __name__ == "__main__":
    main()
