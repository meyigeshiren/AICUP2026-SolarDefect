"""Replay all-data 1280 hotspot fusion, with optional historical rare-outline protection."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import tempfile

import cv2
import numpy as np
import torch

from check_ir_consistency_test import BASE, SMALL, TINY
from diag_common import frame_id
from eval_ir_consistency import PRIMARY, RARE, SEEDS, registered_tracks, route
from eval_ir_field_border import V77_SHA
from eval_ir_resolution_scores import positive_union, rescore
from evaluate import iou, match, to_poly
from expand_ir_polygons import expand
from infer import ModuleClassifier, run
from merge_dual_payload import publish_new
from rootcause import categorize
from rule_reason_candidate import best_sentences, cause
from score_ir_detector_crops import digest
from thermal import ir_to_gray, module_features
from verify_submission_guard import run as submission_guard


def votes_for(rows, frames, pairs):
    tracks, coverage = registered_tracks(frames, rows, pairs)
    arrays = [np.float32([[o["views"][name] for _, _, o in rows] for name in arm]) for arm in (BASE, TINY, SMALL)]
    _, single, mixed, switches, _ = route(*arrays, tracks)
    use_base = [switches[s][PRIMARY] for s in SEEDS]
    votes = np.sum([mixed[s] if use_base[s] else single[s] for s in SEEDS], axis=0)
    return votes, use_base, coverage, tracks


def update_existing(before, proposed, counts, protect_rare=False):
    original = to_poly(before["points"])
    overlap = iou(original, to_poly(proposed["points"]))[0]
    if overlap < .5:
        raise ValueError("Fusion lost a V77 hotspot identity")
    if before["points"] != proposed["points"]:
        counts["proposed_outline_changes"] += 1
        if protect_rare and categorize("hotspot", before["reason"]) in RARE:
            counts["protected_rare_outlines"] += 1
        else:
            before["points"] = proposed["points"]
            counts["applied_outline_changes"] += 1
    return overlap


def insert_new(objects, additions, positives, sentences):
    normals = [i for i, o in enumerate(objects) if o["label"] == "solar_panel"]
    matches = match([to_poly(o["points"]) for o in additions], [to_poly(objects[i]["points"]) for i in normals])
    target = {a: normals[b] for a, b in matches}
    records = []
    for i, (obj, physics) in enumerate(zip(additions, positives, strict=True)):
        sentence = sentences[physics]
        hot = {"points": obj["points"], "label": "hotspot", "reason": sentence}
        if i in target:
            objects[target[i]] = hot
        else:
            objects.append(hot)
        records.append({"index": target[i] if i in target else len(objects) - 1,
                        "matched_v77_normal": i in target, "thermal_cause": physics,
                        "sentence_cause": categorize("hotspot", sentence)})
    return records


def main():
    from ultralytics import YOLO

    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("views", "v77", "images", "clusters", "pairs", "border", "cameras", "detector", "matrix", "test-list", "out"):
        ap.add_argument("--" + k, type=Path, required=True)
    ap.add_argument("--export", "--guarded-export", dest="guarded_export", type=Path)
    ap.add_argument("--protect-rare", action="store_true", help="Reproduce V78's historical rare-outline policy")
    args = ap.parse_args()
    if args.out.exists():
        ap.error("Choose a fresh diagnostic output path")
    if args.guarded_export and (args.guarded_export.exists() or args.guarded_export.resolve() == args.out.resolve()):
        ap.error("Choose a distinct unused export path")
    if not torch.cuda.is_available():
        raise RuntimeError("Run inference on the lab GPU")
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    source_names = ("views", "v77", "clusters", "pairs", "border", "cameras", "detector", "matrix", "test_list")
    hashes = {k: digest(getattr(args, k)) for k in source_names}
    read = lambda path: json.loads(path.read_bytes())
    border, camera = read(args.border), read(args.cameras)
    if (hashes["v77"] != V77_SHA or hashes["detector"] != camera["detector_sha256"] or
            any(hashes[k] != border["input_sha256"][k] for k in ("v77", "views", "clusters", "pairs"))):
        raise ValueError("Different baseline, model, or test inputs")
    views, payload, clusters, pairs = map(read, (args.views, args.v77, args.clusters, args.pairs))
    sentences = best_sentences(read(args.matrix)["matrix"])
    gray = {k for k in views["frames"] if not clusters["palette"][Path(k).name]}
    groups = defaultdict(list)
    for key in sorted(gray):
        groups[clusters["assign"]["IR"][key]].append(key)
    if len(gray) != 496 or set(views["models"]) != set(BASE + TINY + SMALL):
        raise ValueError("Incomplete V77 grayscale inputs")
    detector = YOLO(str(args.detector))
    raw = run(detector, [args.images / Path(k).name for k in sorted(gray)], "IR", .05, .05, 1280)
    del detector
    torch.cuda.empty_cache()
    fresh = {}
    for key in sorted(gray):
        fresh[key] = [{"points": expand(obj["points"], .5) or obj["points"]} for obj in raw[frame_id(key)]
                      if len(obj["points"]) >= 3 and cv2.contourArea(np.float32(obj["points"])) > 1]
    models = {}
    for name, spec in views["models"].items():
        path = Path(spec["checkpoint"])
        if digest(path) != spec["sha256"]:
            raise ValueError(f"Different all-data classifier for {name}")
        models[name] = ModuleClassifier(path, "IR")
    rescore(fresh, args.images, models)
    del models
    print("Completed two-view scores on", sum(map(len, fresh.values())), "high-resolution polygons", flush=True)
    result = {}
    for group, keys in sorted(groups.items()):
        tag = str(group)
        old = {k: views["frames"][k] for k in keys}
        anchors = [(k, i, o) for k, objs in old.items() for i, o in enumerate(objs) if o["scores"]]
        by_geometry = {k: {tuple(map(tuple, o["points"])): o for o in payload[k]} for k in keys}
        old_calls = np.asarray([by_geometry[k][tuple(map(tuple, o["points"]))]["label"] == "hotspot" for k, _, o in anchors])
        votes, switches, coverage, _ = votes_for(anchors, old, pairs)
        audited = border["virtual_sites"][tag]
        if (audited["palette"] or not np.array_equal(votes >= 2, old_calls) or
                old_calls.sum() != audited["hotspots"] or switches != audited["switches"]):
            raise ValueError(f"Could not reproduce V77 at virtual site {tag}")
        new = {k: fresh[k] for k in keys}
        rows = [(k, i, o) for k, objs in new.items() for i, o in enumerate(objs)]
        high_votes, high_switches, high_coverage, tracks = votes_for(rows, new, pairs)
        photo_support = {(rows[i][0], tuple(map(tuple, rows[i][2]["points"]))) for ids in tracks
                         if (high_votes[ids] >= 2).sum() >= 2 for i in ids if high_votes[i] >= 2}
        counts = Counter()
        added = []
        min_overlap = None
        if sum(switches) >= 2:
            for k, i in audited["removed_detector_indices"]:
                obj = by_geometry[k][tuple(map(tuple, old[k][i]["points"]))]
                if args.protect_rare and categorize("hotspot", obj["reason"]) in RARE:
                    counts["protected_border_demotions"] += 1
                else:
                    obj["label"] = "solar_panel"
                    obj.pop("reason")
                    counts["applied_border_demotions"] += 1
        else:
            selected = positive_union(anchors, old_calls, rows, high_votes, True)
            by_key = defaultdict(list)
            for k, _, o in selected:
                by_key[k].append(o)
            for k in keys:
                original = [by_geometry[k][tuple(map(tuple, o["points"]))] for o in old[k] if o["scores"] and
                            by_geometry[k][tuple(map(tuple, o["points"]))]["label"] == "hotspot"]
                fused = by_key[k]
                if len(fused) < len(original):
                    raise ValueError("Missing positive union output")
                for before, proposed in zip(original, fused[:len(original)], strict=True):
                    overlap = update_existing(before, proposed, counts, args.protect_rare)
                    min_overlap = overlap if min_overlap is None else min(min_overlap, overlap)
                extras = fused[len(original):]
                if not extras:
                    continue
                photo = cv2.imread(str(args.images / Path(k).name))
                features = module_features(ir_to_gray(photo), [o["points"] for o in extras])
                has_crack = any(o["label"] == "crack" for o in payload[k.replace("/IR/", "/EO/")])
                physics = [cause(f[2], f[3], f[4], has_crack) for f in features]
                records = insert_new(payload[k], extras, physics, sentences)
                for obj, rec in zip(extras, records, strict=True):
                    rec.update(frame=k, confirmed_elsewhere=(k, tuple(map(tuple, obj["points"]))) in photo_support)
                added.extend(records)
        result[tag] = {"frames": len(keys), "v77_scored": len(anchors), "alternate_scored": len(rows),
                       "v77_hotspots": int(old_calls.sum()), "alternate_hotspots": int((high_votes >= 2).sum()),
                       "original_switches": switches, "alternate_switches": high_switches,
                       "route": "raster" if sum(switches) >= 2 else "union", "counts": dict(counts),
                       "min_iou_proposed_vs_reference": min_overlap, "additions": added,
                       "original_photo_coverage": coverage, "alternate_photo_coverage": high_coverage}
        print(tag, result[tag]["route"], counts, "additions", len(added), flush=True)
    with tempfile.TemporaryDirectory(dir=args.guarded_export.parent if args.guarded_export else None) as scratch:
        replay = Path(scratch) / "replay.json"
        replay.write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False), encoding="utf8")
        guard = submission_guard(replay, args.v77, args.test_list, args.clusters)
        report = {"inputs": hashes, "classifiers": {k: v["sha256"] for k, v in views["models"].items()},
                  "gray_frames": len(gray), "virtual_sites": result, "diagnostic_sha256": digest(replay),
                  "guard": {"severity": guard.exit_code, "items": guard.items}}
        if args.guarded_export:
            publish_new(replay, args.guarded_export)
    with args.out.open("x", encoding="utf8") as fp:
        json.dump(report, fp, indent=1, allow_nan=False)


if __name__ == "__main__":
    main()
