"""Combine the two validated IR branches on an unlabeled site decision and pool official hotspot terms."""
import argparse
from collections import Counter
import json
from pathlib import Path

from diag_oof_audit import HOT_SITES
from score_ir_detector_crops import digest


def summarize(sites):
    n = sum(m["gt"] for m in sites)
    k = sum(m["pred"] for m in sites)
    r = sum(m["R"] * m["gt"] for m in sites) / n if n else 0.
    p = sum(m["P"] * m["pred"] for m in sites) / k if k else 0.
    causes = sorted({name for m in sites for name in m["cause_recall"]})
    return {"gt": n, "pred": k, "tp": sum(m["tp"] for m in sites), "fp": sum(m["fp"] for m in sites),
            "fn": sum(m["fn"] for m in sites), "R": r, "P": p, "F1_TIoU": 2*r*p/(r+p) if r+p else 0.,
            "cause_recall": {c: [sum(m["cause_recall"].get(c, [0, 0])[j] for m in sites) for j in (0, 1)] for c in causes}}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("raster", "geometry", "union", "out"):
        ap.add_argument("--" + name, required=True, type=Path)
    ap.add_argument("--union-overlap", choices=("iou50", "contained80"))
    a = ap.parse_args()
    if a.out.exists():
        ap.error("Choose a fresh output")
    raster, geometry, union = [json.loads(x.read_bytes()) for x in (a.raster, a.geometry, a.union)]
    if (union["geometry_sha256"] != digest(a.geometry) or raster["baseline_sha256"] != geometry["baseline_sha256"] or
            raster["pairs_sha256"] != geometry["pairs_sha256"]):
        raise ValueError("Branches used different incumbent results or photo registrations")
    selected, incumbent, result = [], [], {}
    lost, added = Counter(), Counter()
    for g in HOT_SITES:
        rt, gm, un = raster["sites"][g], geometry["sites"][g], union["sites"][g]
        if rt["scores_sha256"] != un["sources"]["incumbent_sha256"] or gm["sources"] != un["sources"]:
            raise ValueError(f"Different fold/checkpoints in {g}")
        base = rt["results"]["majority"]["incumbent"]
        if base["F1_TIoU"] != gm["metrics"]["incumbent"]["hotspot"]["F1_TIoU"]:
            raise ValueError("Branch baselines disagree")
        switched = sum(rt["seed_switches"]) >= 2
        mode = "switched_raster_untracked" if switched else "positive_union_no_fragments"
        if not switched and a.union_overlap:
            mode += "_" + a.union_overlap
        row = rt["results"]["majority"][mode] if switched else un["metrics"][mode]
        lost.update(z[2] for z in row["lost"])
        added.update(z[2] for z in row["gained"])
        result[g] = {"incumbent_switches": rt["seed_switches"], "selected": mode, "actual": row}
        selected.append(row)
        incumbent.append(base)
    out = {"sources": {k: digest(getattr(a, k)) for k in ("raster", "geometry", "union")}, "sites": result,
           "baseline": summarize(incumbent), "combined": summarize(selected),
           "lost_existing_by_cause": dict(lost), "gained_by_cause": dict(added)}
    with a.out.open("x", encoding="utf-8") as stream:
        json.dump(out, stream, indent=1, allow_nan=False)
    print(out["combined"], dict(lost), dict(added))


if __name__ == "__main__":
    main()
