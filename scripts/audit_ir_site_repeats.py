"""Count distinct modules with a second positive photograph in the deployed V77 and clean LOSO decisions."""
import argparse
import json
from pathlib import Path

import numpy as np

from diag_common import frame_id, load_groups, load_train_gt
from diag_oof_audit import HOT_SITES
from eval_ir_consistency import PRIMARY, SEEDS, registered_tracks, route, verified_inputs
from eval_ir_field_border import V77_SHA
from eval_ir_normal_sites import replicated_tracks
from expand_ir_photo_pairs import merged_pairs
from score_ir_detector_crops import digest


def report_evidence(calls, tracks, coverage):
    count = replicated_tracks(calls, tracks)
    confirmed = sum(np.count_nonzero(calls[g]) for g in tracks if np.count_nonzero(calls[g]) >= 2)
    return {"proposals": len(calls), "positive_predictions": int(calls.sum()), "replicated_modules": count,
            "positive_observations_in_replicated_modules": int(confirmed), "coverage": coverage,
            "passes_two_module_rule": count >= 2}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("scores", "prior", "runs", "groups", "train-root", "train-pairs", "test-pairs",
                 "test-extra", "v77", "clusters", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        p.error("Choose a fresh diagnostic output")
    a.seeds = SEEDS
    groups = load_groups(a.groups)
    gt = load_train_gt("IR", root=a.train_root)
    pairs = json.loads(a.train_pairs.read_bytes())
    labs = {}
    for site in HOT_SITES:
        truth = {k: v for k, v in gt.items() if groups[frame_id(k)] == site}
        _, arrays, tracks, info = verified_inputs(a, site, truth, pairs)
        _, single, mixed, switches, _ = route(*arrays, tracks)
        majority = np.sum([mixed[s] if switches[s][PRIMARY] else single[s] for s in SEEDS], axis=0) >= 2
        labs[site] = dict(report_evidence(majority, tracks, info["geometry_pairs"]), score_sha256=info["sha256"])
    if digest(a.v77) != V77_SHA:
        raise ValueError("Expected the scored V77 artifact")
    v77 = json.loads(a.v77.read_bytes())
    ctr = json.loads(a.clusters.read_bytes())
    test, old_pairs = {}, json.loads(a.test_pairs.read_bytes())
    extra = merged_pairs(a.test_pairs, a.test_extra, "test")
    sites = ctr["assign"]["IR"]
    if set(sites) != {k for k in v77 if "/IR/" in k}:
        raise ValueError("Missing V77 virtual group")
    for site in sorted(set(sites.values())):
        frames = {k: v77[k] for k, g in sites.items() if g == site}
        rows = [(k, i, o) for k, items in frames.items() for i, o in enumerate(items)]
        calls = np.asarray([o["label"] == "hotspot" for _, _, o in rows])
        base, augmented = [registered_tracks(frames, rows, x) for x in (old_pairs, extra)]
        test[site] = {"frames": len(frames), "original": report_evidence(calls, *base),
                      "expanded": report_evidence(calls, *augmented)}
    report = {"sources": {k: digest(getattr(a, k)) for k in ("groups", "train_pairs", "test_pairs", "test_extra", "v77", "clusters")},
              "labeled_fold_predictions": labs, "test_v77": test}
    with a.out.open("x", encoding="utf8") as stream:
        json.dump(report, stream, indent=1, allow_nan=False)
    print("held-out", {k: v["replicated_modules"] for k, v in labs.items()}, flush=True)
    print("test", {k: v["expanded"]["replicated_modules"] for k, v in test.items()}, flush=True)


if __name__ == "__main__":
    main()
