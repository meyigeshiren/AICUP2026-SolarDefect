"""Stage one modality's anchor geometry and audit matched inference without creating a submission."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def prepare(args):
    selected = {}
    source = read(args.input)
    for frame, rows in source.items():
        if f"/{args.mod}/" in frame:
            selected[frame] = [{"label": row["label"] if args.mod == "EO" else "solar_panel",
                                "points": row["points"]} for row in rows]
    if not selected:
        raise ValueError("Empty modality")
    write(args.out, selected)
    write(args.out.with_suffix(".provenance.json"), {
        "source": args.input.name, "source_sha256": digest(args.input), "modality": args.mod,
        "frames": len(selected), "anchors": sum(map(len, selected.values())),
        "anchor_sha256": digest(args.out),
    })


def select_palette(args):
    import cv2
    from ir_promote import is_palette
    frames = read(args.input)
    selection = {}
    for frame, rows in frames.items():
        image = cv2.imread(str(args.images / Path(frame).name))
        if image is None or image.shape[:2] != (512, 640) or "/IR/" not in frame:
            raise ValueError(f"Missing or wrong IR image: {frame}")
        if is_palette(image):
            selection[frame] = rows
    if not 0 < len(selection) < len(frames):
        raise ValueError("Expected both IR renderings")
    write(args.out, selection)


def audit(args):
    from shapely.geometry import Polygon, box
    anchors = read(args.input)
    refined = read(args.refined)
    manifest = read(args.refined.with_suffix(".manifest.json"))
    if (anchors.keys() != refined.keys() or digest(args.input) != manifest["base_sha256"]
            or digest(args.refined) != manifest["output_sha256"]):
        raise ValueError("Source mismatch")
    deltas = {}
    counts = Counter()
    for key, rows in anchors.items():
        width, height = (640, 512) if "/IR/" in key else (1920, 1080)
        changes = []
        for i, (before, after) in enumerate(zip(rows, refined[key], strict=True)):
            if (before.keys() != after.keys() or set(after) != {"label", "points"}
                    or before["label"] != after["label"]):
                raise ValueError(f"Unexpected field change at {key}:{i}")
            counts["anchors"] += 1
            if before["points"] == after["points"]:
                continue
            if "/EO/" in key and before["label"] != "solar_panel":
                raise ValueError(f"Protected EO defect changed at {key}:{i}")
            old = before["points"]
            if len(old) == 2:
                (x1, y1), (x2, y2) = old
                a = box(min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))
            else:
                a = Polygon(old)
            b = Polygon(after["points"])
            if (not a.is_valid or not b.is_valid or b.area <= 1 or b.bounds[0] < 0 or b.bounds[1] < 0
                    or b.bounds[2] > width - 1 or b.bounds[3] > height - 1
                    or a.intersection(b).area / a.union(b).area < 0.5499):
                raise ValueError(f"Unverified outline at {key}:{i}")
            changes.append({"index": i, "anchor": before["points"], "points": after["points"]})
        if changes:
            deltas[key] = changes
            counts["changed"] += len(changes)
    if counts["changed"] != manifest["counts"].get("refined_solar_panel", 0) or not counts["changed"]:
        raise ValueError("Changed outline count differs from inference")
    write(args.out, {"anchor_sha256": digest(args.input), "inference_sha256": digest(args.refined),
                     "frames": len(anchors), "counts": counts, "changes": deltas})
    print(json.dumps({"frames": len(anchors), "changed_frames": len(deltas),
                      "counts": counts, "delta_sha256": digest(args.out)}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="action", required=True)
    for action in (prepare, select_palette, audit):
        group = modes.add_parser(action.__name__)
        group.set_defaults(run=action)
        group.add_argument("--input", type=Path, required=True)
        group.add_argument("--out", type=Path, required=True)
        if action is prepare:
            group.add_argument("--mod", choices=("IR", "EO"), required=True)
        if action is select_palette:
            group.add_argument("--images", type=Path, required=True)
        if action is audit:
            group.add_argument("--refined", type=Path, required=True)
    options = parser.parse_args()
    options.run(options)
