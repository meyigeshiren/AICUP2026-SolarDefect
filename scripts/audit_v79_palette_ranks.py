"""Replay the V79 ranking and compare archived alternatives on identical palette modules."""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from make_ir_single_camera_payload import columns, digest, predict, RARE
from rootcause import categorize


def polygon(points):
    return tuple(map(tuple, points))


def top(scores, count, protected):
    available = np.flatnonzero(~protected)
    order = available[np.argsort(-scores[available], kind="stable")]
    calls = protected.copy()
    calls[order[:count - int(calls.sum())]] = True
    return calls


def run(args):
    data = {k: json.loads(v.read_bytes()) for k, v in vars(args).items() if k != "out"}
    frames, incumbent, final, rare, reasons, old, cxl, raw, by_polygon = [], [], [], [], [], [], [], [], {}
    for frame, expert_rows in sorted(data["expert"]["frames"].items()):
        if not data["clusters"]["palette"][Path(frame).name]:
            continue
        anchors = {polygon(o["points"]): o for o in data["v77"][frame]}
        delivered = {polygon(o["points"]): o for o in data["v79"][frame]}
        used = set()
        for i, result in enumerate(expert_rows):
            if not result["scores"]:
                continue
            p = polygon(result["points"])
            a, b = anchors[p], delivered[p]
            assert p not in used
            used.add(p)
            by_polygon[frame, p] = len(frames)
            frames.append(frame)
            incumbent.append(a["label"] == "hotspot")
            final.append(b["label"] == "hotspot")
            reasons.append(categorize("hotspot", a["reason"]) if incumbent[-1] else "normal")
            rare.append(reasons[-1] in RARE)
            raw.append(np.mean(list(result["scores"].values())))
            old.append(data["old"][frame][str(i)])
            cxl.append(data["cxl"][frame][str(i)])
        assert used == anchors.keys() == delivered.keys()
    frames, incumbent, final, rare, reasons, old, cxl, raw = map(np.asarray,
            (frames, incumbent, final, rare, reasons, old, cxl, raw))
    assert len(frames) == 16441 and len(set(frames)) == 200
    free = np.zeros(len(frames), dtype=bool)
    n = int(incumbent.sum())
    assert np.array_equal(top(old, n, free), incumbent)
    head = data["manifest"]["deployment_head"]
    probability = predict(head, columns(frames, raw))
    assert np.array_equal(top(probability, n, rare), final)
    dino = incumbent.copy()
    for frame, pts, call in data["dino"]["methods"]["crossphoto_same_count"]["edits"]:
        idx = by_polygon[frame, polygon(pts)]
        assert dino[idx] != call
        dino[idx] = call
    assert dino.sum() == n
    cxl_top = top(cxl, n, free)

    def diff(mask):
        up, down = mask & ~incumbent, ~mask & incumbent
        return {"retained": int((mask & incumbent).sum()), "promoted": int(up.sum()),
                "demoted": int(down.sum()), "changed_photos": len(set(frames[up | down])),
                "demoted_causes": dict(Counter(reasons[down])),
                "also_promoted_by_v79": int((up & final).sum()),
                "also_demoted_by_v79": int((down & ~final).sum())}

    report = {"input_sha256": {k: digest(v) for k,v in vars(args).items() if k != "out"},
              "v79": diff(final), "cxl_self_top1264": diff(cxl_top),
              "dino_frozen_crossphoto_top1264": diff(dino),
              "external_head_above_learned_threshold_on_test": int((probability >= head["threshold"]).sum()),
              "sole_expert_locked_vs_v79": int((top(raw, n, rare) != final).sum() // 2),
              "cxl_dino_common_promotions": int((cxl_top & dino & ~incumbent).sum()),
              "cxl_dino_common_demotions": int((~cxl_top & ~dino & incumbent).sum())}
    old_rank, cxl_rank = [rankdata(x) / len(x) for x in (old,cxl)]
    for name, mask in (("promoted", final & ~incumbent), ("demoted", ~final & incumbent)):
        report["v79"][name + "_medians"] = {k: float(np.median(x[mask])) for k,x in
            (("v77_percentile", old_rank), ("cxl_percentile", cxl_rank), ("raptor_raw", raw),
             ("raptor_camera_probability", probability))}
    fusion = .75 * old_rank + .25 * cxl_rank
    report["v77_75_cxl_25_rare_locked_uncapped"] = diff(top(fusion, n, rare))
    additions = np.flatnonzero(~incumbent & cxl_top & dino)
    removals = np.flatnonzero(incumbent & ~rare & ~cxl_top & ~dino)
    additions = additions[np.argsort(-fusion[additions], kind="stable")]
    removals = removals[np.argsort(fusion[removals], kind="stable")]
    report["eligible_joint_add_remove"] = [len(additions), len(removals)]
    # Stop when moving a pair would lower the weighted-rank objective.
    size = min(len(additions), len(removals))
    profitable = int(np.sum(fusion[additions[:size]] > fusion[removals[:size]]))
    report["rank_improving_pairs"] = profitable
    for cap in (40, 60, 80, 100):
        m = incumbent.copy()
        count = min(cap, profitable)
        m[additions[:count]], m[removals[:count]] = True, False
        report[f"agreement_gated_cap_{cap}"] = diff(m)
    return report


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for k in ("v77","v79","expert","old","cxl","dino","clusters","manifest","out"):
        p.add_argument("--" + k, type=Path, required=True)
    args = p.parse_args()
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(run(args), stream, indent=2, allow_nan=False)
