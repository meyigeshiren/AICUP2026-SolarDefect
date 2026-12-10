"""Audit the unlabeled test-time impact of IR rankings against actual v70 and Shot 1 geometries."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ir_palette_route import identify_palette
from rootcause import categorize
from score_ir_context import palette_rerank
from train_cls_v2 import file_hash, load_image


def compare(old, new, ids, selected):
    before = np.array([old[k][i]["label"] == "hotspot" for k, i in ids])
    promoted = np.flatnonzero(~before & selected)
    demoted = np.flatnonzero(before & ~selected)
    lost = Counter(categorize("hotspot", old[ids[j][0]][ids[j][1]]["reason"]) for j in demoted)
    kept = np.flatnonzero(before & selected)
    altered = []
    if new is not None:
        for j in kept:
            k, i = ids[j]
            if new[k][i]["reason"] != old[k][i]["reason"]:
                altered.append((k, i))
    return {"previous": int(before.sum()), "selected": int(selected.sum()), "added": len(promoted),
            "removed": len(demoted), "preserved": len(kept), "removed_previous_sentences": dict(lost),
            "retained_hotspot_sentences_changed": len(altered) if new is not None else None}


def align_source(reference, objects, scored):
    """Restore index alignment across the six unscored, collinear normals removed in Shot 1."""
    aligned, omitted = [], []
    cursor = 0
    for index, prior in enumerate(reference):
        if cursor < len(objects) and objects[cursor]["points"] == prior["points"]:
            aligned.append(objects[cursor])
            cursor += 1
        elif str(index) not in scored and prior["label"] == "solar_panel":
            from ir_context import contour
            try:
                contour(prior["points"])
            except ValueError:
                aligned.append(prior)
                omitted.append(index)
            else:
                raise ValueError("Source removed a valid panel")
        else:
            raise ValueError("Source changed a scored polygon or removed an anomaly")
    if cursor != len(objects):
        raise ValueError("Source added a polygon or reordered detector outputs")
    return aligned, omitted


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("v70", "v76", "sites", "old-scores", "images", "runs", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    def read(path):
        return json.loads(path.read_bytes())
    variants = {"pretrained_refit": "all_cxl_s0.test.json", "multiview_self_mmd": "all_cxl_s0_self.test.json",
                "tent": "all_cxl_s0.tent.json"}
    saved = {"pretrained_refit": "all_cxl_s0.ir.json", "multiview_self_mmd": "all_cxl_s0_self.ir.json"}
    sources = {v: read(path) for v, path in (("v70", args.v70), ("v76", args.v76))}
    old_model = read(args.old_scores)
    new_models = {v: read(args.runs / name) for v, name in variants.items()}
    data = {v: read(args.runs / name) for v, name in saved.items()}
    v70 = sources["v70"]
    keys = sorted(k for k in v70 if "/IR/" in k)
    eo = sorted(set(v70) - set(keys))
    sites = read(args.sites)["assign"]["IR"]
    if set(sites) != set(keys):
        raise ValueError("Virtual site table lacks test IR frames")
    unscored_removed = {}
    for name, candidate in {**sources, **data}.items():
        if set(candidate) != set(v70) or any(candidate[k] != v70[k] for k in eo):
            raise ValueError(f"Changed image set or EO predictions on {name}")
        for k in keys:
            candidate[k], omitted = align_source(v70[k], candidate[k], old_model.get(k, {}))
            if omitted:
                unscored_removed.setdefault(name, []).extend((k, i) for i in omitted)
    render = {}
    grouped = defaultdict(list)
    for k in keys:
        indices = sorted(int(i) for i in old_model.get(k, {}))
        for name, model in new_models.items():
            if set(model.get(k, {})) != set(map(str, indices)):
                raise ValueError(f"Missing {name} score in {k}")
        for i in indices:
            if (i < 0 or i >= len(v70[k])) or any(not 0 <= values[k][str(i)] <= 1 for values in [old_model, *new_models.values()]):
                raise ValueError(f"Invalid index or posterior in {k}")
        polygons = [v70[k][i]["points"] for i in indices]
        render[k] = identify_palette(load_image(args.images / Path(k).name), polygons)
        grouped[sites[k]].extend((k, i) for i in indices)
    result = {}
    for name, score_table in new_models.items():
        for anchor, source in sources.items():
            all_ids, all_calls = [], []
            per_site = {}
            actual = data.get(name) if anchor == "v70" else None
            for site, ids in sorted(grouped.items()):
                old = [old_model[k][str(i)] for k, i in ids]
                new = [score_table[k][str(i)] for k, i in ids]
                prior = np.array([source[k][i]["label"] == "hotspot" for k,i in ids])
                calls = palette_rerank([old, new], prior, [render[k] for k, i in ids])
                if actual is not None and any((actual[k][i]["label"] == "hotspot") != call for (k,i), call in zip(ids, calls)):
                    raise ValueError(f"Reconstructed selection disagrees with actual {name} on {site}")
                per_site[site] = {"modules": len(ids), "old_vs_new_spearman": float(spearmanr(old, new).statistic),
                                  "vs_anchor": compare(source, actual, ids, calls)}
                all_ids.extend(ids)
                all_calls.extend(calls)
            all_calls = np.asarray(all_calls, dtype=bool)
            result[f"{name}/{anchor}"] = {"sites": per_site, "matches_materialized_labels": actual is not None,
                                          "vs_v70": compare(sources["v70"], actual, all_ids, all_calls),
                                          "vs_v76": compare(sources["v76"], actual, all_ids, all_calls)}
    out = {"official_test_labels_used": False, "ir_frames": len(keys), "scored_modules": sum(map(len, grouped.values())),
           "render_distribution": dict(Counter(render.values())), "unscored_collinear_normals_removed": unscored_removed,
           "inputs_sha256": {str(path.name): file_hash(path) for path in [args.v70, args.v76, args.sites, args.old_scores,
                            *(args.runs / f for f in [*variants.values(), *saved.values()])]}, "comparisons": result}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(out, f, indent=2, allow_nan=False)
    for key, row in result.items():
        print(key, {v:(row[v]["added"], row[v]["removed"]) for v in ("vs_v70", "vs_v76")}, flush=True)


if __name__ == "__main__":
    main()
