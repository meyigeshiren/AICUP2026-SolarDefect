"""Compare V77's luminance input with a cross-fitted inverse camera palette on real and rendered IR crops."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from check_ir_consistency_test import BASE, SMALL, TINY
from diag_common import frame_id, load_groups, load_train_gt
from diag_oof_audit import HOT_SITES
from eval_ir_consistency import physical_agreement, registered_tracks, score_calls, verified_inputs, PRIMARY, SEEDS, route
from eval_ir_detected_cutpoints import top_count
from eval_ir_field_border import V77_SHA
from expand_ir_photo_pairs import merged_pairs
from fit_ir_camera_palette import decoder, decode
from infer import ModuleClassifier
from ir_method_outputs import write_methods
from rootcause import categorize
from score_ir_detector_crops import crop_views, digest

PALETTE_MODELS = TINY + SMALL[:2]
RATE = 1264 / 16447


def camera_render(gray, table):
    colored = table[gray]
    colored[gray <= 8] = 0
    ok, encoded = cv2.imencode(".jpg", colored, [cv2.IMWRITE_JPEG_QUALITY, 95,
                               cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444])
    if not ok:
        raise RuntimeError("JPEG simulation failed")
    return cv2.imdecode(encoded, cv2.IMREAD_COLOR)


def probabilities(image, objects, models):
    result = defaultdict(list)
    for start in range(0, len(objects), 32):
        for name, values in crop_views(image, [o["points"] for o in objects[start:start + 32]], models):
            if not np.isfinite(values).all():
                raise ValueError("Nonfinite module probability")
            result[name].extend(values)
    return result


def route_masks(scores, tracks):
    arrays = [np.float32([scores[name] for name in members]) for members in (BASE, TINY, SMALL)]
    _, self_only, mixed, switches, _ = route(*arrays, tracks)
    seeds = [mixed[s] if switches[s][PRIMARY] else self_only[s] for s in SEEDS]
    return [sum(mask.astype(int) for mask in seeds) >= 2, *seeds], [switches[s][PRIMARY] for s in SEEDS]


def palette_score(scores):
    return np.mean([np.asarray(scores[k], dtype=np.float32).mean(1) for k in PALETTE_MODELS], axis=0)


def load_models(specs, names, expected_groups=None):
    models = {}
    for name in names:
        spec = specs[name]
        path = Path(spec["checkpoint"])
        if digest(path) != spec["sha256"] or (expected_groups is not None and set(spec["train_groups"]) != expected_groups):
            raise ValueError(f"Different source or training groups for {name}")
        models[name] = ModuleClassifier(path, "IR")
    return models


def compare_folds(a, fit):
    truth_all = load_train_gt("IR", root=a.train_root)
    groups = load_groups(a.groups)
    pairs = json.loads(a.pairs.read_bytes())
    # Use the second independent photo half to decode the first half's rendering.
    table, other = [np.uint8(record["bgr_table"]) for record in fit["fits"]]
    lookup = decoder(other)
    output = {}
    for site in HOT_SITES:
        truth = {k: v for k, v in truth_all.items() if groups[frame_id(k)] == site}
        rows, native_arrays, tracks, info = verified_inputs(a, site, truth, pairs)
        models = load_models(info["models"], BASE + TINY + SMALL, set(groups.values()) - {site})
        native = {name: arr[i] for arr, members in zip(native_arrays, (BASE, TINY, SMALL), strict=True)
                  for i, name in enumerate(members)}
        modes = {"native": native, "camera_luminance": defaultdict(list), "camera_inverse": defaultdict(list)}
        by_frame = defaultdict(list)
        for k, _, o in rows:
            by_frame[k].append(o)
        if [o for items in by_frame.values() for o in items] != [o for _, _, o in rows]:
            raise ValueError("Held-out proposals are interleaved")
        errors = []
        for k, items in by_frame.items():
            gray = cv2.imread(str(a.train_root / "IR/image" / Path(k).name), cv2.IMREAD_GRAYSCALE)
            if gray is None:
                raise FileNotFoundError(k)
            image = camera_render(gray, table)
            inverse = decode(image, lookup)
            mask = gray > 16
            if mask.any():
                errors.append(float(np.mean(np.abs(gray[mask].astype(float) - inverse[mask]))))
            for name, variant in (("camera_luminance", image), ("camera_inverse", cv2.cvtColor(inverse, cv2.COLOR_GRAY2BGR))):
                for member, values in probabilities(variant, items, models).items():
                    modes[name][member].extend(values)
        summaries = {}
        for name, scores in modes.items():
            masks, switches = route_masks(scores, tracks)
            palette_mask = top_count(palette_score(scores), round(len(rows) * RATE))
            methods = dict(zip(("majority", "seed0", "seed1", "seed2"), masks, strict=True))
            methods["fixed_palette_count"] = palette_mask
            summary = {"switches": switches}
            for method, mask in methods.items():
                stats, hits = score_calls(truth, rows, mask)
                summary[method] = {"metric": stats.row(), "hits": sorted(hits)}
            summaries[name] = summary
        del models
        print(site, {n: [(r[k]["metric"]["tp"], r[k]["metric"]["fp"]) for k in
              ("majority", "fixed_palette_count")] for n, r in summaries.items()}, flush=True)
        for result in summaries.values():
            for method in ("majority", "seed0", "seed1", "seed2", "fixed_palette_count"):
                baseline = set(summaries["native"][method]["hits"])
                hits = set(result[method]["hits"])
                result[method]["lost_vs_native"] = sorted(baseline - hits)
                result[method]["gained_vs_native"] = sorted(hits - baseline)
        for result in summaries.values():
            for item in result.values():
                if isinstance(item, dict):
                    item.pop("hits")
        output[site] = {"proposals": len(rows), "score_sha256": info["sha256"],
                        "classifiers": {k: s["sha256"] for k, s in info["models"].items()},
                        "median_frame_inverse_MAE": float(np.median(errors)), "methods": summaries}
    return output


def compare_test(a, fit):
    v77, views = (json.loads(p.read_bytes()) for p in (a.v77, a.views))
    if digest(a.v77) != V77_SHA or digest(a.clusters) != fit["input_sha256"]["clusters"]:
        raise ValueError("Different V77 test inputs")
    clusters = json.loads(a.clusters.read_bytes())
    pairs = merged_pairs(a.pairs, a.extra_pairs, "test")
    if any(digest(getattr(a, k)) != fit["input_sha256"][k] for k in ("pairs", "extra_pairs")):
        raise ValueError("Photo splits must match the fitted camera palette")
    heldout_lookup = {}
    for i, names in enumerate(fit["photo_parts"]):
        lookup = decoder(np.uint8(fit["fits"][1-i]["bgr_table"]))
        heldout_lookup.update(dict.fromkeys(names, lookup))
    keys = sorted(k for k in views["frames"] if clusters["palette"][Path(k).name])
    if set(heldout_lookup) != {Path(k).name for k in keys}:
        raise ValueError("Unexpected palette test partition")
    models = load_models(views["models"], PALETTE_MODELS, {f"G{i:02d}" for i in range(1, 13)})
    old, decoded, rows, official = [], defaultdict(list), [], []
    frames = {k: views["frames"][k] for k in keys}
    for k in keys:
        image = cv2.imread(str(a.images / Path(k).name))
        scalar = decode(image, heldout_lookup[Path(k).name])
        valid = []
        polygons = {tuple(map(tuple, o["points"])): o for o in v77[k]}
        for i, obj in enumerate(frames[k]):
            if not obj["scores"]:
                continue
            rows.append((k, i, obj))
            official.append(polygons[tuple(map(tuple, obj["points"]))])
            valid.append(obj)
            old.append(np.mean([obj["scores"][m] for m in PALETTE_MODELS]))
        for member, values in probabilities(cv2.cvtColor(scalar, cv2.COLOR_GRAY2BGR), valid, models).items():
            decoded[member].extend(values)
    original = np.asarray([o["label"] == "hotspot" for o in official])
    count = int(original.sum())
    if count != 1264 or not np.array_equal(top_count(np.asarray(old), count), original):
        raise ValueError("The five original models did not reproduce every palette label")
    alternative = palette_score(decoded)
    tracks, coverage = registered_tracks(frames, rows, pairs)
    scores = {"v77": np.asarray(old), "inverse": alternative, "half": (np.asarray(old) + alternative) / 2}
    metrics = {}
    if a.method_bank:
        write_methods(a.method_bank, a.v77, rows, original, {n: top_count(v, count) for n, v in scores.items()})
    for name, values in scores.items():
        calls = top_count(values, count)
        agreement, pos = physical_agreement(calls, tracks)
        demote = set(np.flatnonzero(original & ~calls))
        promote = set(np.flatnonzero(~original & calls))
        other_positive, other_normal = set(), set()
        for ids in tracks:
            for i in ids:
                other = ids[ids != i]
                if original[other].all():
                    other_positive.add(i)
                elif not original[other].any():
                    other_normal.add(i)
        metrics[name] = {"same_positives": int((calls & original).sum()), "changed_each_way": len(demote),
                         "demoted_sentence_causes": dict(Counter(categorize("hotspot", official[i]["reason"]) for i in demote)),
                         "positive_view_agreement": agreement, "positive_tracks": pos,
                         "promotions_with_other_v77_views_all_hot": len(promote & other_positive),
                         "demotions_with_other_v77_views_all_normal": len(demote & other_normal)}
        print(name, metrics[name], flush=True)
    return {"models": {k: views["models"][k]["sha256"] for k in models}, "modules": len(rows),
            "frames": len(keys), "count": count, "photo_coverage": coverage, "metrics": metrics}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    cli = p.add_subparsers(dest="mode", required=True)
    for mode, names in (("folds", ("scores", "prior", "runs", "train-root", "groups")),
                        ("test", ("v77", "views", "images", "clusters", "extra-pairs"))):
        sub = cli.add_parser(mode)
        if mode == "test":
            sub.add_argument("--method-bank", type=Path, help="Save all camera rankings for full-file replay")
        for n in ("palette", "pairs", "out", *names):
            sub.add_argument("--" + n, required=True, type=Path)
    args = p.parse_args()
    if args.out.exists():
        p.error("Choose a fresh diagnostic report")
    if not torch.cuda.is_available():
        raise RuntimeError("Run the model on the lab GPU")
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    args.seeds = SEEDS
    fit = json.loads(args.palette.read_bytes())
    result = compare_folds(args, fit) if args.mode == "folds" else compare_test(args, fit)
    sources = {k: digest(v) for k, v in vars(args).items() if isinstance(v, Path) and v.is_file() and k != "out"}
    with args.out.open("x", encoding="utf8") as fp:
        json.dump({"mode": args.mode, "inputs": sources, "results": result}, fp, indent=1, allow_nan=False)


if __name__ == "__main__":
    main()
