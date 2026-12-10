"""Replay the counted, three-seed, external-model, and multiview IR decision rules on test crops."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from check_ir_consistency_test import BASE, SMALL, TINY
from diag_common import frame_id, load_groups, load_train_gt
from diag_oof_audit import HOT_SITES, f1_threshold
from eval_ir_consistency import SEEDS, registered_tracks, route
from eval_ir_detected_cutpoints import selections
from eval_ir_field_border import V77_SHA
from eval_real_ir_palette import ranking_calls
from hotspot_cutpoints import seed_scores
from ir_method_outputs import polygon_key, write_methods
from score_ir_detector_crops import digest


def calibration(train, groups_path, runs):
    gt = load_train_gt("IR", root=train)
    groups = load_groups(groups_path)
    rates = []
    for site in HOT_SITES:
        objects = [obj for frame, obs in gt.items() if groups[frame_id(frame)] == site for obj in obs]
        rates.append(sum(x["label"] == "hotspot" for x in objects) / len(objects))
    thresholds = {}
    for seed in SEEDS:
        oof = seed_scores(runs, seed)
        thresholds[seed] = f1_threshold(np.concatenate([oof[g][1] for g in HOT_SITES]),
                                        np.concatenate([oof[g][2] for g in HOT_SITES]))
    return float(np.median(rates)), thresholds


def site_masks(rows, frames, pairs, cap_rate, thresholds):
    arms = [np.array([[o["views"][name] for _, _, o in rows] for name in members], dtype=np.float32)
            for members in (BASE, TINY, SMALL)]
    tracks, _ = registered_tracks(frames, rows, pairs)
    adapted, single, mixed, switches, _ = route(*arms, tracks)
    votes = defaultdict(list)
    cap = round(cap_rate * len(rows))
    for seed in SEEDS:
        # The count-method experiment used the seed-0 base in all three runs.
        methods = selections(adapted[seed], arms[0][0].mean(1), None, cap, True)
        methods.update(xsite=adapted[seed] >= thresholds[seed], self_otsu=single[seed], geometric=mixed[seed])
        methods.update({name: mixed[seed] if flag else single[seed] for name, flag in switches[seed].items()})
        for name, mask in methods.items():
            votes[name].append(mask)
    return {name: np.sum(arms, axis=0) >= 2 for name, arms in votes.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "views", "expert", "pairs", "clusters", "train", "groups", "runs", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--camera-fit", type=Path, help="Export the two independently trained camera heads")
    a = parser.parse_args()
    if digest(a.reference) != V77_SHA:
        raise ValueError("Expected V77 geometry for these archived classifiers")
    datasets = {k: json.loads(getattr(a, k).read_bytes()) for k in ("reference", "views", "expert", "pairs", "clusters")}
    flags = datasets["clusters"]["palette"]
    expert = datasets["expert"]
    views = datasets["views"]
    if expert["view_order"] != views["view_order"] or views["view_order"] != ["original", "horizontal_flip"]:
        raise ValueError("Incompatible classifier views")
    cap_rate, thresholds = calibration(a.train, a.groups, a.runs)
    print("Training-only rate and held-out thresholds", cap_rate, thresholds, flush=True)
    sites = defaultdict(dict)
    for k,v in sorted(views["frames"].items()):
        sites[datasets["clusters"]["assign"]["IR"][k]][k] = v
    a.out.mkdir(parents=True, exist_ok=True)
    for color in (False, True):
        scope = "palette" if color else "gray"
        all_rows, original, site_outputs = [], [], []
        expert_scores, legacy = [], []
        for site, frames in sorted(sites.items()):
            frames = {k:v for k,v in frames.items() if flags[Path(k).name] == color}
            if not frames:
                continue
            rows = []
            for key, objects in frames.items():
                source = {polygon_key(o["points"]): o["label"] for o in datasets["reference"][key]}
                for i, (obj, ext) in enumerate(zip(objects, expert["frames"][key], strict=True)):
                    if obj["points"] != ext["points"] or bool(obj["scores"]) != bool(ext["scores"]):
                        raise ValueError(f"Classifier proposal alignment differs at {key}[{i}]")
                    if not obj["scores"]:
                        continue
                    rows.append((key, i, obj))
                    original.append(source[polygon_key(obj["points"])] == "hotspot")
                    expert_scores.append(np.mean([ext["scores"][m] for m in ("raptor0","raptor1","raptor2")]))
                    legacy.append(np.mean([obj["scores"][m] for m in TINY + SMALL[:2]]))
            site_outputs.append(site_masks(rows, frames, datasets["pairs"], cap_rate, thresholds))
            all_rows.extend(rows)
        masks = {name: np.concatenate([s[name] for s in site_outputs]) for name in site_outputs[0]}
        original = np.asarray(original)
        experts = ranking_calls(np.asarray(legacy), np.asarray(expert_scores), original.mean())
        if color and not np.array_equal(original, experts["v70_rank"][1]):
            raise ValueError("Five-model palette baseline no longer reproduces V77")
        masks.update({name: selected for name, (_, selected) in experts.items()})
        if a.camera_fit:
            from fit_ir_camera_fusion import features, predict
            from eval_ir_detected_cutpoints import top_count
            fit = json.loads(a.camera_fit.read_bytes())
            x = features([k for k, _, _ in all_rows], legacy, expert_scores)
            camera_masks = {}
            for name, entry in fit["cameras"].items():
                head = entry["deployment_head"]
                prob = predict(head, x)
                camera_masks[name+"_fixed"] = top_count(prob, int(original.sum()))
                camera_masks[name+"_auto"] = prob >= head["threshold"]
            write_methods(a.out/(scope+"_fit.methods.json"), a.reference, all_rows, original, camera_masks)
        write_methods(a.out / (scope + ".methods.json"), a.reference, all_rows, original, masks)
        print(scope, len(all_rows), {k:int(m.sum()) for k,m in masks.items()}, flush=True)


if __name__ == "__main__":
    main()
