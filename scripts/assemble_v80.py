"""Replay V80 from the two public predictions, matched geometry deltas, and EO top-13 patch."""
import argparse
from collections import Counter
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def apply_geometry(data, delta, allowed):
    counts = Counter()
    for frame, changes in delta["changes"].items():
        if frame not in allowed:
            raise ValueError(f"Geometry outside its intended scope: {frame}")
        seen = set()
        for change in changes:
            index = change["index"]
            row = data[frame][index]
            if index in seen or row["points"] != change["anchor"]:
                raise ValueError(f"Geometry anchor mismatch: {frame} at {index}")
            seen.add(index)
            row["points"] = change["points"]
            counts[row["label"]] += row["points"] != change["anchor"]
    return counts


def apply_cracks(data, shot1, patch):
    """Test identities on the exact original Shot 1, carry labels to the same V78 indices."""
    additions = set()
    for test, label, reason in zip(*[iter(patch)] * 3, strict=True):
        name, index = test["path"][1:].split("/")
        frame = name.replace("~1", "/").replace("~0", "~")
        index = int(index)
        row = data[frame][index]
        if (test["op"] != "test" or test["value"] != shot1[frame][index]
                or "/EO/" not in frame or (frame,index) in additions
                or row["label"] != "solar_panel" or "reason" in row):
            raise ValueError(f"Crack anchor mismatch: {frame} at {index}")
        if label != {"op":"replace", "path":test["path"]+"/label", "value":"crack"}:
            raise ValueError("Unexpected crack label edit")
        if reason["op"] != "add" or reason["path"] != test["path"]+"/reason" or not reason["value"].strip():
            raise ValueError("Unexpected crack reason edit")
        row.update(label="crack", reason=reason["value"])
        additions.add((frame,index))
    if len(additions) != 13:
        raise ValueError("Expected thirteen crack promotions")
    return additions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("v77","v78","shot1","ir-delta","eo-delta","cracks","clusters","kit","out","manifest"):
        parser.add_argument("--"+name, type=Path, required=True)
    a = parser.parse_args()
    v77, v78, shot1 = map(read, (a.v77,a.v78,a.shot1))
    if v77.keys() != v78.keys() or shot1.keys() != v78.keys():
        raise ValueError("Input frame sets differ")
    flags = read(a.clusters)["palette"]
    eo = {k for k in v78 if "/EO/" in k}
    palette = {k for k in v77 if "/IR/" in k and flags[Path(k).name]}
    gray = v77.keys() - eo - palette
    data = {k: copy.deepcopy(v78[k] if k in eo else v77[k]) for k in v77}
    ir_counts = apply_geometry(data, read(a.ir_delta), palette)
    eo_counts = apply_geometry(data, read(a.eo_delta), eo)
    additions = apply_cracks(data, shot1, read(a.cracks))
    counts = Counter()
    for frame, rows in data.items():
        reference = v78[frame] if frame in eo else v77[frame]
        region = "eo" if frame in eo else "palette" if frame in palette else "gray"
        for i,(old,new) in enumerate(zip(reference, rows, strict=True)):
            counts[region+"_"+new["label"]] += 1
            if (frame,i) not in additions and dict(old, points=new["points"]) != new:
                raise ValueError(f"Unexpected identity or reason change: {frame} at {i}")
            if frame in gray and old != new:
                raise ValueError(f"Unexpected grayscale change: {frame} at {i}")
    if (len(gray),len(palette),len(eo),sum(ir_counts.values()),counts["eo_crack"]) != (496,200,696,15546,86):
        raise ValueError("Unexpected frame, geometry or crack count")
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False).encode("utf8")
    with tempfile.TemporaryDirectory() as tmp:
        staged = Path(tmp)/a.out.name
        staged.write_bytes(payload)
        subprocess.run([sys.executable, str(a.kit/"make_submission.py"), "--check", str(staged),
                        "--test-images", str(a.kit/"test_images.csv")], check=True)
    manifest = {"output":a.out.name, "sha256":hashlib.sha256(payload).hexdigest(),
                "official_format_exit":0, "frames":{"gray":len(gray),"palette":len(palette),"eo":len(eo)},
                "counts":dict(counts), "ir_geometry_by_v77_label":dict(ir_counts),
                "eo_geometry_by_v78_label":dict(eo_counts), "eo_promotions":len(additions),
                "inputs":{p.name:digest(p) for p in (a.v77,a.v78,a.shot1,a.ir_delta,a.eo_delta,a.cracks,a.clusters)}}
    for path, blob in ((a.out,payload),(a.manifest,(json.dumps(manifest,indent=2)+"\n").encode())):
        if path.exists():
            if path.read_bytes() != blob:
                raise FileExistsError(path)
        else:
            with path.open("xb") as handle:
                handle.write(blob)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
