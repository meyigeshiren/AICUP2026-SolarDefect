"""Store independent hotspot decisions on identified reference polygons for replay."""
import hashlib
import json
from pathlib import Path

import numpy as np


def polygon_key(points):
    return tuple(tuple(point) for point in points)


def write_methods(path, reference, rows, original, masks):
    if len(original) != len(rows):
        raise ValueError("Reference mask and detector rows disagree")
    keys = [(frame, polygon_key(obj["points"])) for frame, _, obj in rows]
    if len(set(keys)) != len(keys):
        raise ValueError("Ambiguous detector polygons")
    methods = {}
    for name, values in masks.items():
        mask = np.asarray(values)
        if mask.dtype != np.bool_ or mask.shape != original.shape:
            raise ValueError(f"Invalid hotspot decisions for {name}")
        edits = [[rows[i][0], rows[i][2]["points"], bool(mask[i])] for i in np.flatnonzero(mask != original)]
        methods[name] = {"positives": int(mask.sum()), "edits": edits}
    report = {"reference_sha256": hashlib.sha256(Path(reference).read_bytes()).hexdigest(),
              "rows": len(rows), "reference_positives": int(original.sum()), "methods": methods}
    with Path(path).open("x", encoding="utf8") as stream:
        json.dump(report, stream, separators=(",", ":"), allow_nan=False)


def apply_edits(payload, edits):
    by_frame = {}
    for frame, points, hot in edits:
        if not isinstance(hot, bool) or "/IR/" not in frame:
            raise ValueError("Invalid hotspot decision")
        key = polygon_key(points)
        choices = by_frame.setdefault(frame, {})
        if key in choices:
            raise ValueError(f"Repeated change for a polygon in {frame}")
        choices[key] = hot
    for frame, choices in by_frame.items():
        # Copy only the objects that change so methods can share the same source data.
        objects = list(payload[frame])
        seen = set()
        for i, obj in enumerate(objects):
            key = polygon_key(obj["points"])
            if key not in choices:
                continue
            if key in seen or (obj["label"] == "hotspot") == choices[key]:
                raise ValueError(f"Reference labels or polygon identity changed in {frame}")
            seen.add(key)
            updated = dict(obj, label="hotspot" if choices[key] else "solar_panel")
            updated.pop("reason", None)
            objects[i] = updated
        if len(seen) != len(choices):
            raise ValueError(f"Missing reference polygon in {frame}")
        payload[frame] = objects
    return payload
