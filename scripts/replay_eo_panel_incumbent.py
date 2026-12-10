"""Reconstruct the v47/v70 EO panel geometry on fixed PRB boxes, or audit a normal-only test payload."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from panel_selftrain import read_json
from panel_teacher import sha256
from evaluate import iou, to_poly
from rootcause import categorize


def v25_outlines(rows):
    """v25's exact --mode all filters. The v47 corner matcher only consumes labels and outlines."""
    cracks = [o for o in rows if o["label"] == "crack" and o["score"] >= 0.50]
    crack_polys = [to_poly(o["points"]) for o in cracks]
    panels = [o for o in rows if o["label"] == "solar_panel" and o["score"] >= 0.25
              and all(iou(to_poly(o["points"]), c)[0] < 0.50 for c in crack_polys)]
    return [{"label": o["label"], "points": o["points"]} for o in panels + cracks]


def incumbent(args):
    prb, raw, truth = read_json(args.prb), read_json(args.raw), read_json(args.gt)
    keys = sorted(k for k in truth if "/EO/" in k)
    if not keys or not set(keys) <= prb.keys() or not set(keys) <= raw.keys():
        raise ValueError("Both PRB boxes and v25 scores must cover all requested EO frames")
    selected = {k: [dict(o) for o in prb[k]
                    if o["label"] == "solar_panel" or (o["label"] == "crack" and o["conf"] >= 0.70)] for k in keys}
    outline = {k: v25_outlines(raw[k]) for k in keys}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as temp:
        temp = Path(temp)
        (temp / "prb.json").write_text(json.dumps(selected, allow_nan=False), encoding="utf-8")
        (temp / "outline.json").write_text(json.dumps(outline, allow_nan=False), encoding="utf-8")
        subprocess.run([sys.executable, str(args.corners), "--base", str(temp / "prb.json"),
                        "--outline", str(temp / "outline.json"), "--min-iou", "0.70", "--out", str(args.out)],
                       check=True)
    return {"command": sys.argv, "images": len(keys), "prb_sha256": sha256(args.prb), "raw_sha256": sha256(args.raw),
            "corners_code_sha256": sha256(args.corners), "incumbent_sha256": sha256(args.out),
            "note": "Organizer PRB and the v25 all-data outline teacher both saw G03 during training."}


def audit(args):
    base, candidate = read_json(args.base), read_json(args.candidate)
    if set(base) != set(candidate):
        raise ValueError("Image key mismatch")
    changes, causes, fixed_rows = Counter(), Counter(), []
    for key, old in sorted(base.items()):
        current = candidate[key]
        if len(current) != len(old):
            raise ValueError(f"Different object counts at {key}")
        for i, (before, after) in enumerate(zip(old, current)):
            if "/EO/" not in key or before["label"] != "solar_panel":
                if before != after:
                    raise ValueError(f"Protected object changed: {key}[{i}]")
                if before["label"] in {"hotspot", "crack"}:
                    causes[categorize(before["label"], before["reason"])] += 1
                    fixed_rows.append([key, i, before])
                continue
            if {k: v for k, v in before.items() if k != "points"} != {k: v for k, v in after.items() if k != "points"}:
                raise ValueError(f"EO metadata changed: {key}[{i}]")
            changes["EO_normal_anchors"] += 1
            if before["points"] != after["points"]:
                changes["EO_normal_geometry_changes"] += 1
    fingerprint = hashlib.sha256(json.dumps(fixed_rows, ensure_ascii=False, sort_keys=True,
                                            separators=(",", ":")).encode("utf-8")).hexdigest()
    return {"command": sys.argv, "base_sha256": sha256(args.base), "candidate_sha256": sha256(args.candidate),
            "images": len(base), "counts": changes, "unchanged_anomalies_by_inferred_text_cause": causes,
            "unchanged_anomaly_key_index_geometry_reason_sha256": fingerprint}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    compose = sub.add_parser("corners")
    for name in ("prb", "raw", "gt", "out"):
        compose.add_argument("--" + name, required=True, type=Path)
    compose.add_argument("--corners", type=Path, default=Path(__file__).with_name("eo_oriented_corners.py"))
    check = sub.add_parser("audit")
    for name in ("base", "candidate"):
        check.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.report.exists() or (args.command == "corners" and args.out.exists()):
        raise FileExistsError("Choose fresh artifact and report paths")
    result = incumbent(args) if args.command == "corners" else audit(args)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.report.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
