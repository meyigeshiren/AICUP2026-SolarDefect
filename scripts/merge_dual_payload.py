"""Build a submission from IR/EO predictions, validate its geometry and record v70 drift."""
import argparse
from collections import Counter
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import cv2
from shapely.geometry import MultiPoint

from rule_reason_candidate import best_sentences, cause
from rootcause import categorize
from thermal import ir_to_gray, module_features
from verify_submission_guard import DEFAULT_SIZE, FAILED, Report, load_strict, modality, polygon_issue, run as guard


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_prediction(path):
    report = Report()
    value = load_strict(path, report)
    if value is FAILED or report.count("ERROR") or not isinstance(value, dict):
        raise ValueError(f"Invalid input {path}: {report.text()}")
    return value


def merge_ir_palette(gray, palette, keys, flags):
    ir = [k for k in keys if modality(k) == "IR"]
    if set(flags) != {Path(k).name for k in ir} or any(type(v) is not bool for v in flags.values()):
        raise ValueError("Automatic palette map must cover every IR frame with a boolean flag")
    return {k: (palette if flags[Path(k).name] else gray).get(k, []) for k in ir}


def has_null(value):
    if isinstance(value, dict):
        return any(has_null(v) for v in value.values())
    if isinstance(value, list):
        return any(has_null(v) for v in value)
    return value is None


def clean_geometry(data, sizes, *, fill_missing=False):
    removed = []
    for key, rows in data.items():
        if not isinstance(rows, list):
            raise ValueError(f"Expected an array in {key}")
        valid = []
        for i, row in enumerate(rows):
            if not isinstance(row, dict):
                raise ValueError(f"Invalid object in {key}[{i}]")
            points = row.get("points")
            size = sizes.get(key, DEFAULT_SIZE[modality(key)])
            issue = polygon_issue(points, size, tol=0.)
            if issue:
                if (row.get("label") == "solar_panel" and
                        (issue == "zero-area rectangle" or
                         issue in {"self-intersecting or invalid polygon", "zero-area polygon"} and
                         MultiPoint(points).convex_hull.area == 0)):
                    removed.append([key, i])
                    continue
                raise ValueError(f"{key}[{i}]: {issue}")
            if fill_missing and row.get("reason") is None and "reason" in row:
                # Models may emit the official kit's null placeholder before text assignment.
                del row["reason"]
            if has_null(row):
                raise ValueError(f"Null field in {key}[{i}]")
            if row.get("label") not in {"solar_panel", "hotspot" if modality(key) == "IR" else "crack"}:
                raise ValueError(f"Invalid label or modality in {key}[{i}]")
            valid.append(row)
        data[key] = valid
    return removed


def matches(reference, new, priority=()):
    from shapely.strtree import STRtree
    from evaluate import to_poly, iou
    if len(reference) == len(new) and all(a["points"] == b["points"] for a, b in zip(reference, new)):
        shapes = {tuple(map(tuple, row["points"])) for row in new}
        if len(shapes) == len(new):
            return {i: i for i in range(len(new))}
    new_polys = [to_poly(o["points"]) for o in new]
    tree = STRtree(new_polys)
    pairs = []
    for i, obj in enumerate(reference):
        poly = to_poly(obj["points"])
        if poly is None:
            continue
        for j in tree.query(poly):
            overlap = iou(poly, new_polys[j])[0]
            if overlap >= .5:
                pairs.append((i not in priority, -overlap, obj["label"] != new[j]["label"], i, int(j)))
    result, used = {}, set()
    for _, _, _, i, j in sorted(pairs):
        if i not in result and j not in used:
            result[i] = j
            used.add(j)
    return result


def assign_reasons(data, reference, matrix, images, lock_rare):
    sentences = best_sentences(matrix)
    eo_default = max(sorted(matrix), key=lambda s: min(matrix[s][c] for c in ("C_struct", "C_surface", "C_impact")))
    changed = Counter()
    for key, rows in data.items():
        ir = modality(key) == "IR"
        if not (ir and lock_rare) and all(o["label"] == "solar_panel" or
                                         isinstance(o.get("reason"), str) and o["reason"].strip() for o in rows):
            continue
        original = reference[key]
        rare = {i for i, o in enumerate(original) if ir and lock_rare and o["label"] == "hotspot"
                and categorize("hotspot", o.get("reason") or "") in {"H_bypass", "H_cellcrack"}}
        paired = matches(original, rows, rare)
        for i, old in enumerate(original):
            if old["label"] == "solar_panel":
                continue
            reason = old.get("reason")
            if not isinstance(reason, str) or not reason.strip():
                continue
            j = paired.get(i)
            if i in rare:
                if j is None:
                    rows.append(dict(old))
                    changed["rare_added"] += 1
                elif rows[j]["label"] != old["label"] or rows[j].get("reason") != reason:
                    rows[j] = dict(rows[j], label=old["label"], reason=reason)
                    changed["rare_restored"] += 1
            elif j is not None and rows[j]["label"] == old["label"] and not str(rows[j].get("reason") or "").strip():
                rows[j]["reason"] = reason
                changed["inherited"] += 1
        missing = [o for o in rows if o["label"] != "solar_panel" and not str(o.get("reason") or "").strip()]
        if missing and ir:
            image = cv2.imread(str(images / key))
            if image is None:
                raise FileNotFoundError(images / key)
            eo_crack = any(o["label"] == "crack" for o in data.get(key.replace("/IR/", "/EO/"), []))
            features = module_features(ir_to_gray(image), [o["points"] for o in missing])
            for row, feat in zip(missing, features, strict=True):
                row["reason"] = sentences[cause(*feat[2:5], eo_crack)]
        else:
            for row in missing:
                row["reason"] = eo_default
        changed["generated"] += len(missing)
    return dict(changed)


def build(args):
    official = args.kit / "make_submission.py"
    test_list = args.kit / "test_images.csv"
    with test_list.open(encoding="utf-8-sig", newline="") as stream:
        keys = [r["filename"] for r in csv.DictReader(stream)]
    expected = set(keys)
    sources = {m: read_prediction(path) for m, path in (("IR", args.ir), ("EO", args.eo))}
    for mod, source in sources.items():
        if set(source) - expected:
            raise ValueError(f"Unexpected {mod} image keys")
    palette_path = getattr(args, "ir_palette", None)
    palette_count = None
    if palette_path:
        if not args.clusters:
            raise ValueError("--ir-palette requires the automatic palette map in --clusters")
        flags = json.loads(args.clusters.read_bytes())["palette"]
        color = read_prediction(palette_path)
        if set(color) - expected:
            raise ValueError("Unexpected image keys in color IR input")
        sources["IR"] = merge_ir_palette(sources["IR"], color, keys, flags)
        palette_count = sum(flags.values())
    reference = read_prediction(args.reference)
    if set(reference) != expected:
        raise ValueError("Reference test keys disagree with official list")
    # The official kit treats omitted image keys as zero detections.
    data = {k: sources[modality(k)].get(k, []) for k in reference}
    # Validate geometry before using it for matching or extracting temperature features.
    # The 696 IR and 696 EO frames use the kit's fixed modality sizes. Cluster metadata
    # is only telemetry and cannot waive a boundary check.
    removed = clean_geometry(data, {}, fill_missing=True)
    changes = assign_reasons(data, reference, json.loads(args.matrix.read_bytes())["matrix"],
                             args.test_root, args.lock_rare_reasons)
    # Rare locks can restore a reference polygon. Check the final output again.
    removed += clean_geometry(data, {})
    if any(not isinstance(o.get("reason"), str) or not o["reason"].strip()
           for rows in data.values() for o in rows if o["label"] != "solar_panel"):
        raise ValueError("Empty or invalid anomaly reason")
    for path in (args.out, args.manifest):
        if path.exists():
            raise FileExistsError(path)
        path.parent.mkdir(parents=True, exist_ok=True)
    if args.out.resolve() == args.manifest.resolve():
        raise ValueError("Submission and manifest must be distinct")
    with tempfile.TemporaryDirectory(dir=args.out.parent) as temp:
        tmp = Path(temp) / args.out.name
        tmp.write_bytes(json.dumps(data, ensure_ascii=False, allow_nan=False).encode("utf-8"))
        env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
        check = subprocess.run([sys.executable, str(official), "--check", str(tmp), "--test-images", str(test_list)],
                               capture_output=True, encoding="utf-8", env=env)
        if check.returncode:
            raise ValueError(check.stdout + check.stderr)
        telemetry = None
        if getattr(args, "compare_reference", False):
            try:
                telemetry = guard(tmp, args.reference, test_list, args.clusters)
            except Exception as exc:
                telemetry = Report()
                telemetry.add("ERROR", "telemetry.execution", f"{type(exc).__name__}: {exc}")
        paths = {"ir": args.ir, "eo": args.eo, "reference": args.reference,
                 "matrix": args.matrix, "test_list": test_list, "official_checker": official}
        if args.clusters and args.clusters.is_file():
            paths["clusters"] = args.clusters
        if palette_path:
            paths["ir_palette"] = palette_path
        record = {"sha256": digest(tmp), "output": str(args.out), "command": sys.argv,
                  "inputs": {k: {"path": str(v), "sha256": digest(v)} for k, v in paths.items()},
                  "official": {"exit": check.returncode, "stdout": check.stdout}, "frames": len(data),
                  "counts": dict(Counter(o["label"] for rows in data.values() for o in rows)),
                  "palette_overrides": palette_count,
                  "omitted_source_frames": {m: sum(modality(k) == m and k not in src for k in keys)
                                            for m, src in sources.items()},
                  "removed_collinear_normals": removed, "reason_changes": changes,
                  "geometry": "simple, positive area; pixel-edge domain [0,width] x [0,height]",
                  "lock_rare": args.lock_rare_reasons}
        if telemetry is not None:
            record["guard"] = {"code": telemetry.exit_code, "items": telemetry.items}
        if args.provenance:
            provenance = args.provenance if isinstance(args.provenance, list) else [args.provenance]
            metadata = [json.loads(path.read_bytes()) for path in provenance]
            record["model_provenance"] = metadata[0] if len(metadata) == 1 else metadata
            record["provenance_inputs"] = [{"path": str(path), "sha256": digest(path)} for path in provenance]
        with tempfile.TemporaryDirectory(dir=args.manifest.parent) as staged:
            manifest = Path(staged) / "manifest.json"
            manifest.write_text(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
            publish_new(manifest, args.manifest)
            try:
                publish_new(tmp, args.out)
            except OSError:
                args.manifest.unlink()
                raise
    print(check.stdout, end="")
    if telemetry is not None:
        print(telemetry.text(("ERROR", "WARN")))
    print("Dropped degenerate normal panels:", len(removed))
    print(record["sha256"], args.out)


def publish_new(staged, dest):
    if os.name == "nt":
        # On Windows same-volume rename fails if the target exists.
        staged.rename(dest)
    else:
        os.link(staged, dest)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("ir", "eo", "reference", "kit", "matrix", "test-root", "out", "manifest"):
        p.add_argument("--" + arg, type=Path, required=True)
    p.add_argument("--clusters", type=Path)
    p.add_argument("--ir-palette", type=Path, help="Use this IR payload only on frames marked as pseudocolor in --clusters")
    p.add_argument("--provenance", type=Path, action="append",
                   help="Parent candidate or training commands, seeds and weight digests; repeat per component")
    p.add_argument("--lock-rare-reasons", action="store_true")
    p.add_argument("--compare-reference", action="store_true", help="Include optional reference drift statistics")
    build(p.parse_args())


if __name__ == "__main__":
    main()
