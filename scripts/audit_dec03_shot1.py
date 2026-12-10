"""Compare the delivered fixed-count expert experiment with its two public anchors."""
import argparse
from collections import Counter
import json
from pathlib import Path

from rootcause import categorize
from score_ir_detector_crops import digest


def audit(candidate, v77, v78, outlines, flags):
    if candidate.keys() != v77.keys() or candidate.keys() != v78.keys():
        raise ValueError("Image lists disagree")
    counts = Counter()
    for frame, rows in candidate.items():
        if "/EO/" in frame:
            if rows != outlines[frame]:
                raise ValueError(f"EO differs from the selected outlines in {frame}")
            for a, b in zip(rows, v78[frame], strict=True):
                if a["points"] != b["points"]:
                    counts["changed_eo_" + a["label"]] += 1
            continue
        old = v77[frame]
        if not flags[Path(frame).name]:
            if rows != old:
                raise ValueError(f"Grayscale predictions differ in {frame}")
            counts["gray_frames"] += 1
            continue
        counts["palette_frames"] += 1
        for a, b in zip(rows, old, strict=True):
            if a["points"] != b["points"]:
                raise ValueError(f"Palette geometry differs in {frame}")
            was, now = b["label"] == "hotspot", a["label"] == "hotspot"
            counts["palette_old"] += was
            counts["palette_new"] += now
            counts["promoted"] += now and not was
            counts["demoted"] += was and not now
            if was and categorize("hotspot", b["reason"]) in {"H_cellcrack", "H_bypass"}:
                counts["rare_reference"] += 1
                if a != b:
                    raise ValueError(f"Rare reference changed in {frame}")
    if (counts["gray_frames"],counts["palette_frames"],counts["palette_old"],counts["palette_new"]) != (496,200,1264,1264):
        raise ValueError(f"Unexpected test split or hotspot count: {counts}")
    return dict(counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("candidate","v77","v78","outlines","clusters"):
        parser.add_argument("--"+name,required=True,type=Path)
    args = parser.parse_args()
    inputs = [json.loads(p.read_bytes()) for p in vars(args).values()]
    print(json.dumps({"sha256":digest(args.candidate),"counts":audit(*inputs[:4],inputs[4]["palette"])}))
