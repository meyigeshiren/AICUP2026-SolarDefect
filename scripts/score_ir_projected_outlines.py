"""Compare cross-photo projections with and without target-image confirmation."""
import argparse
from collections import Counter
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from audit_ir_projected_hotspots import append_new_outlines, projected_methods
from diag_common import frame_id, load_groups, load_train_gt
from diag_oof_audit import HOT_SITES
from eval_ir_camera_colormap import PALETTE_MODELS, load_models, probabilities
from eval_ir_consistency import PRIMARY, SEEDS, route, score_calls, verified_inputs
from eval_ir_detected_cutpoints import top_count
from eval_ir_field_border import V77_SHA
from expand_ir_photo_pairs import merged_pairs
from rootcause import categorize
from score_ir_detector_crops import digest


def ranking_terms(prob):
    return np.column_stack((prob.mean(axis=1), (prob[:, 0] + prob[:, 3]) / 2,
                            (prob[:, 1] + prob[:, 4]) / 2, prob[:, 2]))


def select_proposals(rows, count, proposals, models, images):
    prob = np.array([[o["scores"][name] for name in PALETTE_MODELS] for _, _, o in rows])
    terms = ranking_terms(prob)
    if count <= 0 or count > len(terms):
        raise ValueError("Invalid incumbent count")
    cuts = np.sort(terms, axis=0)[-count]
    selected = []
    for k, i, obj in proposals:
        image = cv2.imread(str(images / Path(k).name))
        if image is None:
            raise FileNotFoundError(k)
        views = probabilities(image, [obj], models)
        candidate = ranking_terms(np.float32([[np.mean(views[m][0]) for m in PALETTE_MODELS]]))[0]
        above = candidate >= cuts
        if above[0] and np.count_nonzero(above[1:]) >= 2:
            selected.append((k, i, obj))
    return selected, cuts.tolist()


def probe_fold(a, site, groups, truth_all, pairs, expanded):
    truth = {k: v for k,v in truth_all.items() if groups[frame_id(k)] == site}
    rows, arrays, tracks, info = verified_inputs(a, site, truth, pairs)
    _, single, mixed, switches, _ = route(*arrays, tracks)
    calls = np.sum([mixed[s] if switches[s][PRIMARY] else single[s] for s in SEEDS], axis=0) >= 2
    frames = {k: [] for k in truth}
    for (k, i, obj), hot in zip(rows, calls, strict=True):
        frames[k].append((i, obj, hot))
    variants, _ = projected_methods(frames, expanded)
    models = load_models(info["models"], PALETTE_MODELS, set(groups.values()) - {site})
    kept, cuts = select_proposals(rows, int(calls.sum()), variants["missing_one"], models, a.train_root / "IR/image")
    original, old_hits = score_calls(truth, rows, calls)
    positive = [r for r, hot in zip(rows, calls, strict=True) if hot] + kept
    scored, hits = score_calls(truth, positive, np.ones(len(positive), dtype=bool))
    return {"original": original.row(), "scored": scored.row(), "gained": sorted(hits-old_hits),
            "lost": sorted(old_hits-hits), "proposed": len(variants["missing_one"]), "confirmed": len(kept),
            "score_thresholds": cuts, "models": {m: info["models"][m]["sha256"] for m in PALETTE_MODELS}}


def probe_palette(a, pairs):
    v77, incumbent, views, clusters = [json.loads(p.read_bytes()) for p in
        (a.v77, a.incumbent, a.views, a.clusters)]
    if digest(a.v77) != V77_SHA:
        raise ValueError("Expected V77 reference geometry")
    passed = None
    if a.validation:
        folds = json.loads(a.validation.read_bytes())["results"]
        if set(folds) != set(HOT_SITES):
            raise ValueError("Incomplete supplied validation")
        passed = (all(not v["lost"] and v["scored"]["fp"] <= v["original"]["fp"] for v in folds.values())
                  and any(v["gained"] for v in folds.values()))
    frames = {k: [(i, o, o["label"] == "hotspot") for i,o in enumerate(items)]
              for k,items in v77.items() if "/IR/" in k and clusters["palette"][Path(k).name]}
    rows = [(k, i, o) for k in sorted(frames) for i,o in enumerate(views["frames"][k]) if o["scores"]]
    labels = {k: {tuple(map(tuple, o["points"])): hot for _,o,hot in x} for k,x in frames.items()}
    actual = np.asarray([labels[k][tuple(map(tuple, o["points"]))] for k,_,o in rows])
    mean = np.asarray([np.mean([o["scores"][m] for m in PALETTE_MODELS]) for _,_,o in rows])
    if len(frames) != 200 or actual.sum() != 1264 or not np.array_equal(actual, top_count(mean, 1264)):
        raise ValueError("The V77 palette scorer does not reproduce its labels")
    variants, _ = projected_methods(frames, pairs, witnesses=True)
    models = load_models(views["models"], PALETTE_MODELS, {f"G{i:02d}" for i in range(1, 13)})
    kept, cuts = select_proposals(rows, 1264, variants["missing_one"], models, a.images)
    added = Counter()
    selected = variants["missing_one"] if a.selection == "all" else kept
    for k, _, obj in selected:
        reasons = obj["other_reasons"]
        if a.selection == "v78" and (not passed or not all(reasons) or len({categorize("hotspot", s) for s in reasons}) != 1):
            continue
        # A preceding verification stage may already have promoted a target in this photo.
        old = [(k, i, x) for i,x in enumerate(incumbent[k]) if x["label"] == "hotspot"]
        if len(append_new_outlines(old, [(k, -1, obj)])) == len(old):
            continue
        counts = Counter(s for s in reasons if s)
        item = {"points": obj["points"], "label": "hotspot"}
        if counts:
            item["reason"] = min(counts, key=lambda s: (-counts[s], s))
        incumbent[k].append(item)
        added[categorize("hotspot", item["reason"]) if counts else "automatic_at_merge"] += 1
    if a.export:
        with a.export.open("x", encoding="utf8") as f:
            json.dump(incumbent, f, ensure_ascii=False, allow_nan=False)
    return {"selection": a.selection, "passed_fold_conditions": passed, "proposed": len(variants["missing_one"]),
            "confirmed_by_five_models_and_two_seeds": len(kept), "applied_causes": dict(added),
            "score_thresholds": cuts, "payload_sha256": digest(a.export) if a.export else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cli = parser.add_subparsers(dest="mode", required=True)
    for mode, names in (("folds", ("scores", "prior", "runs", "train-root", "groups")),
                        ("palette", ("views", "v77", "incumbent", "clusters", "images"))):
        sub = cli.add_parser(mode)
        for n in ("pairs", "extra-pairs", "out", *names):
            sub.add_argument("--"+n, type=Path, required=True)
        if mode == "palette":
            sub.add_argument("--export", type=Path)
            sub.add_argument("--selection", choices=("all", "confirmed", "v78"), default="all")
            sub.add_argument("--validation", type=Path, help="Include an existing fold comparison")
    a = parser.parse_args()
    if a.mode == "palette" and a.selection == "v78" and not a.validation:
        parser.error("The historical V78 replay requires --validation")
    if a.out.exists() or (getattr(a, "export", None) and (a.export.exists() or a.export.resolve() == a.out.resolve())):
        parser.error("Use distinct unused output paths")
    if not torch.cuda.is_available():
        raise RuntimeError("Use the lab GPU")
    a.seeds = SEEDS
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    src = {k: digest(v) for k,v in vars(a).items() if isinstance(v, Path) and v.is_file()}
    expanded = merged_pairs(a.pairs, a.extra_pairs, "train" if a.mode == "folds" else "test")
    if a.mode == "folds":
        groups = load_groups(a.groups)
        truth = load_train_gt("IR", root=a.train_root)
        pairs = json.loads(a.pairs.read_bytes())
        results = {g: probe_fold(a,g,groups,truth,pairs,expanded) for g in HOT_SITES}
    else:
        results = probe_palette(a, expanded)
    with a.out.open("x", encoding="utf8") as stream:
        json.dump({"sources": src, "results": results}, stream, indent=1, allow_nan=False)
    print(a.mode, {k: (v["scored"]["tp"], v["scored"]["fp"]) for k,v in results.items()}
          if a.mode == "folds" else results, flush=True)


if __name__ == "__main__":
    main()
