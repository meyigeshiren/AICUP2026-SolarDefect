"""Measure fixed-count test ranking changes and physical-view agreement without test annotations."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from eval_ir_consistency import physical_agreement, registered_tracks
from eval_real_ir_palette import ranking_calls
from rootcause import categorize
from score_ir_detector_crops import digest


def mixed_track_support(reference, member_calls, tracks):
    """Count interventions supported by all expert models on all photos of a mixed incumbent track."""
    reference, member_calls = np.asarray(reference, dtype=bool), np.asarray(member_calls, dtype=bool)
    if member_calls.ndim != 2 or member_calls.shape[1] != reference.size:
        raise ValueError("Expert calls do not align with the incumbent")
    eligible_up, eligible_down = [], []
    mixed = 0
    for ids in tracks:
        positive = reference[ids]
        if positive.all() or not positive.any():
            continue
        mixed += 1
        block = member_calls[:, ids]
        if block.all():
            eligible_up.extend(ids[~positive].tolist())
        elif not block.any():
            eligible_down.extend(ids[positive].tolist())
    return mixed, eligible_up, eligible_down


def audit(args):
    base, old, expert, clusters, pairs, external = [json.loads(p.read_bytes()) for p in
        (args.base, args.old, args.expert, args.clusters, args.pairs, args.external)]
    if expert["raw_sha256"] != digest(args.base) or expert["view_order"] != ["original", "horizontal_flip"]:
        raise ValueError("Expert used a different detector or views")
    models = {f"raptor{i}" for i in range(3)}
    if set(expert["models"]) != models or any(expert["models"][m]["sha256"] != external["model_sha256"][m] for m in models):
        raise ValueError("Test expert differs from the real-camera validation ensemble")
    ir = {k for k in base if "/IR/" in k}
    if ir != old.keys() or ir != expert["frames"].keys() or {Path(k).name for k in ir} != clusters["palette"].keys():
        raise ValueError("Incomplete IR inputs")
    frames = {k: base[k] for k in sorted(ir) if clusters["palette"][Path(k).name]}
    rows, old_scores, new_scores, member_scores = [], [], [], []
    for key, objects in frames.items():
        for i, (obj, result) in enumerate(zip(objects, expert["frames"][key], strict=True)):
            if result["points"] != obj["points"] or bool(result["scores"]) != (str(i) in old[key]):
                raise ValueError(f"Detector score alignment differs in {key}/{i}")
            if not result["scores"]:
                if obj["label"] != "solar_panel":
                    raise ValueError("A hotspot has no score")
                continue
            if result["scores"].keys() != models:
                raise ValueError("Missing expert member score")
            rows.append((key, i, obj))
            old_scores.append(old[key][str(i)])
            scores = [result["scores"][m] for m in sorted(models)]
            member_scores.append(scores)
            new_scores.append(np.mean(scores))
    old_scores, new_scores = np.asarray(old_scores), np.asarray(new_scores)
    if not np.isfinite([old_scores, new_scores]).all():
        raise ValueError("Nonfinite score")
    reference = np.array([obj["label"] == "hotspot" for _, _, obj in rows])
    methods = ranking_calls(old_scores, new_scores, reference.mean())
    if not np.array_equal(reference, methods["v70_rank"][1]):
        raise ValueError("Original five-member ranking did not exactly reproduce incumbent palette labels")
    tracks, coverage = registered_tracks(frames, rows, pairs)
    result = {}
    for name, (_, calls) in methods.items():
        agreement, positive_tracks = physical_agreement(calls, tracks)
        removed = np.flatnonzero(reference & ~calls)
        result[name] = {"count": int(calls.sum()), "promoted": int((calls & ~reference).sum()), "demoted": len(removed),
                        "existing_reason_demotions": dict(Counter(categorize("hotspot", rows[i][2]["reason"]) for i in removed)),
                        "physical_positive_agreement": agreement, "physical_positive_tracks": positive_tracks}
    members = np.asarray(member_scores).T
    individual_calls = [ranking_calls(old_scores, s, reference.mean())["raptor_rank"][1] for s in members]
    mixed, up, down = mixed_track_support(reference, individual_calls, tracks)
    reasons = Counter(categorize("hotspot", rows[i][2]["reason"]) for i in down)
    core = {"mixed_incumbent_tracks": mixed, "eligible_promotions": len(up), "eligible_demotions": len(down),
            "eligible_existing_reasons": dict(reasons), "max_fixed_count_swaps": min(len(up), len(down)),
            "max_fixed_count_swaps_protecting_bypass_cellcrack":
                min(len(up), len(down) - reasons["H_bypass"] - reasons["H_cellcrack"])}
    return {"palette_frames": len(frames), "scored_modules": len(rows), "coverage": coverage, "methods": result,
            "mixed_tracks_unanimous_external": core,
            "input_sha256": {key: digest(getattr(args, key)) for key in ("base", "old", "expert", "clusters", "pairs", "external")}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "old", "expert", "clusters", "pairs", "external", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new report path")
    result = audit(args)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    print(json.dumps(result["methods"]))


if __name__ == "__main__":
    main()
