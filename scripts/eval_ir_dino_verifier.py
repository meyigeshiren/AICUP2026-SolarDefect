"""Measure an independent hotspot verifier on the exact V76 held-out detector crops."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from diag_common import ClassStats, frame_id, load_groups, load_train_gt
from diag_oof_audit import HOT_SITES
from eval_ir_consistency import PRIMARY, SEEDS, logit_calls, route, score_calls, verified_inputs
from eval_ir_detected_cutpoints import top_count
from eval_ir_site_otsu import otsu_calls
from score_ir_detector_crops import digest


def verify_calls(current, switched, independent, base, adapted):
    """Only veto in the low-agreement branch. Bound additions to the stable branch."""
    verified = current & independent if switched else current.copy()
    rescued = verified.copy()
    budget = int(current.sum()) // 20
    if not switched and budget:
        near = top_count(adapted, 2 * int(current.sum()))
        eligible = np.flatnonzero(~current & near & independent & otsu_calls(base))
        order = np.argsort(-adapted[eligible], kind="stable")
        rescued[eligible[order[:budget]]] = True
    return {"v76": current, "verify": verified, "verify_and_rescue": rescued}


def aligned_context_probabilities(path, site, rows, info):
    meta = json.loads(path.with_suffix(".meta.json").read_bytes())
    expected_groups = set(info["models"]["base"]["train_groups"])
    if (meta["score_sha256"] != digest(path) or meta["base_sha256"] != info["raw_sha256"] or
            meta["held_out"] != site or set(meta["model_training_groups"]) != expected_groups or
            meta["expand_px"] != info["expand_px"] or meta["seed"] != 0 or
            meta["palette"] != "native" or meta["tent_lr"] != 0):
        raise ValueError(f"Detector, split or verifier configuration disagrees for {site}")
    scores = json.loads(path.read_bytes())
    if {(key, int(i)) for key, items in scores.items() for i in items} != {(key, i) for key, i, _ in rows}:
        raise ValueError(f"Verifier and V76 scored different detector polygons in {site}")
    values = np.array([scores[key][str(i)] for key, i, _ in rows])
    if not np.all(np.isfinite(values) & (values >= 0) & (values <= 1)):
        raise ValueError(f"Invalid verifier probabilities in {site}")
    return values, meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("scores", "runs", "prior", "pairs", "dino", "baseline", "train-root", "groups", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a fresh report path")
    args.seeds = SEEDS
    groups = load_groups(args.groups)
    annotations = load_train_gt("IR", root=args.train_root)
    pairs = json.loads(args.pairs.read_bytes())
    baseline = json.loads(args.baseline.read_bytes())
    summaries, sources = {}, {}
    totals = defaultdict(lambda: defaultdict(ClassStats))
    for site in HOT_SITES:
        truth = {k: v for k, v in annotations.items() if groups[frame_id(k)] == site}
        rows, arrays, tracks, info = verified_inputs(args, site, truth, pairs)
        probabilities, meta = aligned_context_probabilities(args.dino / f"{site.lower()}_dino_s0_oof.json", site, rows, info)
        dino = logit_calls(probabilities)
        sources[site] = {"v76_scores_sha256": info["sha256"], "dino": meta}
        adapted, self_calls, mixed, switches, _ = route(*arrays, tracks)
        per_seed = {}
        for seed in SEEDS:
            switched = switches[seed][PRIMARY]
            current = mixed[seed] if switched else self_calls[seed]
            base_probs = arrays[0][seed].mean(axis=1, dtype=np.float32).astype(float)
            per_seed[str(seed)] = verify_calls(current, switched, dino, base_probs, adapted[seed])
        per_seed["majority"] = {method: np.sum([per_seed[str(s)][method] for s in SEEDS], axis=0) >= 2
                                for method in per_seed["0"]}
        summaries[site] = {}
        for seed, masks in per_seed.items():
            evaluated = {method: score_calls(truth, rows, mask) for method, mask in masks.items()}
            ref_stats, ref_hits = evaluated["v76"]
            ref_row = ref_stats.row()
            if seed != "majority":
                old = baseline["detail"][seed][PRIMARY][site]
                if (any(ref_row[k] != old[k] for k in ("pred", "tp", "cause_recall")) or
                        abs(ref_row["F1_TIoU"] - old["F1_TIoU"]) > 1e-9):
                    raise ValueError(f"Failed to reproduce archived V76 for {site}/{seed}")
            summaries[site][seed] = {}
            for method, (stats, hits) in evaluated.items():
                totals[seed][method].merge(stats)
                summaries[site][seed][method] = dict(stats.row(),
                    lost_matches=dict(Counter(hit[2] for hit in ref_hits - hits)),
                    gained_matches=dict(Counter(hit[2] for hit in hits - ref_hits)))
    pooled = {s: {method: stats.row() for method, stats in methods.items()} for s, methods in totals.items()}
    avg = {}
    for site, results in {**summaries, "pooled": pooled}.items():
        avg[site] = {}
        for method in results["0"]:
            values = [results[str(s)][method]["F1_TIoU"] for s in SEEDS]
            avg[site][method] = {"mean": float(np.mean(values)), "sample_std": float(np.std(values, ddof=1))}
    report = {"sources": sources, "baseline_sha256": digest(args.baseline), "by_site": summaries,
              "pooled": pooled, "seed_mean_std": avg}
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print(json.dumps(avg), flush=True)


if __name__ == "__main__":
    main()
