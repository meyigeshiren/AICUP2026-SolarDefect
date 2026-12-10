"""Blend newly matched EO masks once against original corners; emit V78-indexed normal-only deltas."""
import argparse
from collections import Counter
from pathlib import Path

from panel_geometry_delta import digest, read, write
from eval_eo_outline_weights import frame_features, interpolate, pick, vertices


def select(args):
    base, old_tta, target, shot1, new, rules = (read(path) for path in (
        args.original, args.old_tta, args.v78, args.shot1, args.raw_delta, args.rules))
    rule = rules["deployment_rules"]["short_side"]
    counts, changes, routes = Counter(), {}, Counter()
    if digest(args.original) != new["anchor_sha256"]:
        raise ValueError("Original anchors differ from the raw inference")
    for key, rows in base.items():
        w = pick("short_side", rule, frame_features(rows))
        routes[str(w)] += 1
        delta = {o["index"]: o for o in new["changes"].get(key, [])}
        edits = []
        for i, (orig, teacher, before, current) in enumerate(zip(
                rows, old_tta[key], target[key], shot1[key], strict=True)):
            if len({o["label"] for o in (orig, teacher, before, current)}) != 1:
                raise ValueError(f"Labels or order differ: {key}:{i}")
            old = orig["points"]
            midpoint = interpolate(old, teacher["points"], .5)
            learned = interpolate(old, teacher["points"], w) if orig["label"] == "solar_panel" else midpoint
            if before["points"] != midpoint or current["points"] != learned:
                raise ValueError(f"V78/V79 historical outline replay differs: {key}:{i}")
            counts["anchors"] += 1
            if i not in delta:
                continue
            match = delta[i]
            if orig["label"] != "solar_panel" or match["anchor"] != old:
                raise ValueError(f"Cannot match normal panel: {key}:{i}")
            after = match["points"]
            if vertices(old).shape != (4, 2) or vertices(after).shape != (4, 2):
                counts["non_quad_fallback"] += 1
                continue
            points = interpolate(old, after, w)
            if points == old and old != after:
                counts["interpolation_fallback"] += 1
                continue
            if points != before["points"]:
                edits.append({"index": i, "anchor": before["points"], "points": points})
                counts["changed"] += 1
        if edits:
            changes[key] = edits
    if not counts["changed"] or len(base) != 696:
        raise ValueError("Incomplete EO replay")
    write(args.out, {"anchor_sha256": digest(args.v78), "frames": len(base),
                     "counts": counts, "changes": changes})
    write(args.out.with_suffix(".manifest.json"), {
        "sha256": {k: digest(v) for k, v in vars(args).items()}, "rule": rule,
        "frames_per_weight": routes, "counts": counts, "changed_frames": len(changes),
        "raw_matched_changes": new["counts"]["changed"], "unmatched_additions": 0,
    })
    print(counts, routes, len(changes))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("original", "old-tta", "v78", "shot1", "raw-delta", "rules", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    select(parser.parse_args())
