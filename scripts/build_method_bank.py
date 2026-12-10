"""Materialize independent IR and EO experiment arms, with the other V78 components held fixed."""
import argparse
from collections import Counter
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

from evaluate import iou, to_poly
from ir_method_outputs import apply_edits
from merge_dual_payload import assign_reasons, clean_geometry, publish_new, read_prediction
from score_ir_detector_crops import digest


def region(key, flags):
    return "eo" if "/EO/" in key else "palette" if flags[Path(key).name] else "gray"


def eo_changes(source, target, changes, sentence):
    result = dict(target)
    changed = set()
    for entry in changes:
        name, index, points, *target_label = entry
        if len(target_label) > 1 or target_label and not isinstance(target_label[0], bool):
            raise ValueError("EO decision must select either a crack or a normal module")
        is_crack = target_label[0] if target_label else True
        prior_label = "solar_panel" if is_crack else "crack"
        key = "test/EO/image/" + name
        old, new = source[key][index], target[key][index]
        if (key, index) in changed or old["points"] != points or old["label"] != prior_label:
            raise ValueError("EO proposal identity differs from its scoring source")
        if (new["label"] != old["label"] or
                iou(to_poly(points), to_poly(new["points"]))[0] < .5):
            raise ValueError(f"EO proposal cannot be mapped to the V78 outline at {key}[{index}]")
        if result[key] is target[key]:
            result[key] = list(target[key])
        changed.add((key, index))
        if is_crack:
            result[key][index] = dict(new, label="crack", reason=sentence)
        else:
            normal = dict(new, label="solar_panel")
            normal.pop("reason", None)
            result[key][index] = normal
    return result


def write_validated(data, name, args, known):
    encoded = json.dumps(data, ensure_ascii=False, allow_nan=False).encode("utf8")
    sha = hashlib.sha256(encoded).hexdigest()
    same = known.get(sha)
    if same is not None:
        return dict(same, identical_to=same["file"])
    file = args.output / (name + ".json")
    if file.exists() and digest(file) != sha:
        raise FileExistsError(file)
    with tempfile.TemporaryDirectory(dir=args.output) as temp:
        path = Path(temp) / file.name
        path.write_bytes(encoded)
        check = subprocess.run([sys.executable, str(args.kit / "make_submission.py"), "--check", str(path),
                                "--test-images", str(args.kit / "test_images.csv")], capture_output=True,
                               env={**os.environ, "PYTHONIOENCODING":"utf-8"})
        if check.returncode:
            raise ValueError(check.stdout.decode("utf8", "replace") + check.stderr.decode("utf8", "replace"))
        if not file.exists():
            publish_new(path, file)
    record = {"file":file.name, "sha256":sha, "official_format_exit":check.returncode,
              "counts":dict(Counter(o["label"] for obs in data.values() for o in obs))}
    known[sha] = record
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "outside", "eo-reference", "clusters", "kit", "test-root", "matrix", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--bank", action="append", nargs=2, default=[], metavar=("REGION", "METHODS_JSON"))
    parser.add_argument("--prediction", action="append", nargs=2, default=[], metavar=("REGION", "RAW_JSON"))
    a = parser.parse_args()
    if not a.bank and not a.prediction:
        parser.error("Supply at least one bank or prediction")
    a.output.mkdir(parents=True, exist_ok=True)
    ref, outside, eo = [read_prediction(path) for path in (a.reference, a.outside, a.eo_reference)]
    flags = json.loads(a.clusters.read_bytes())["palette"]
    matrix = json.loads(a.matrix.read_bytes())["matrix"]
    text = max(sorted(matrix), key=lambda s:min(matrix[s][c] for c in ("C_struct","C_surface","C_impact")))
    with (a.kit / "test_images.csv").open(encoding="utf-8-sig") as f:
        keys = {r["filename"] for r in csv.DictReader(f)}
    if any(keys != set(v) for v in (ref, outside, eo)):
        raise ValueError("Reference image sets differ from the official list")
    if clean_geometry(outside, {}) or clean_geometry(ref, {}):
        raise ValueError("Expected canonical V77 and V78 reference geometry")
    known, arms, sources = {}, {}, {}
    for is_bank, entries in ((True,a.bank),(False,a.prediction)):
        for scope, path_text in entries:
            path = Path(path_text)
            if scope not in ("eo","gray","palette"):
                raise ValueError(f"Unknown image group {scope}")
            family = path.name.split(".")[0]
            sources[path.name] = digest(path)
            name_prefix = scope + "_" + family
            if is_bank:
                bank = json.loads(path.read_bytes())
                expected = a.eo_reference if scope == "eo" else a.reference
                if bank["reference_sha256"] != digest(expected):
                    raise ValueError(f"{family} used a different reference")
                methods = bank["methods"]
            else:
                methods = {"raw":None}
                raw = read_prediction(path)
                group_keys = {k for k in keys if region(k, flags) == scope}
                if group_keys - raw.keys():
                    raise ValueError(f"Incomplete {scope} model output")
            for method, choices in methods.items():
                name = name_prefix + "_" + method
                if not re.fullmatch(r"[a-zA-Z0-9_+-]+", name) or name in arms:
                    raise ValueError(f"Invalid or duplicate model name {name!r}")
                if not is_bank:
                    data = {k:(raw[k] if region(k, flags) == scope else v) for k,v in outside.items()}
                    clean_geometry(data, {}, fill_missing=True)
                elif scope == "eo":
                    data = eo_changes(eo, outside, choices, text)
                else:
                    baseline = {k:(ref[k] if region(k, flags) == scope else v) for k,v in outside.items()}
                    if any(region(key, flags) != scope for key, _, _ in choices["edits"]):
                        raise ValueError(f"Detector edit outside group {scope}")
                    data = apply_edits(baseline, choices["edits"])
                # For label-only arms all geometry was validated before the loop. Newly assigned
                # reasons use the existing thermal classifier and the same EO context as the output.
                assign_reasons(data, ref, matrix, a.test_root, False)
                if any(not str(o.get("reason") or "").strip() for obs in data.values() for o in obs if o["label"] != "solar_panel"):
                    raise ValueError("An anomaly lacks a reason")
                arms[name] = write_validated(data, name, a, known)
                print(name, arms[name]["counts"], flush=True)
    record = {"inputs":{key:digest(getattr(a,key)) for key in ("reference","eo_reference","outside","clusters","matrix")},
              "official_checker": digest(a.kit/"make_submission.py"), "method_banks":sources, "methods":arms}
    output = a.output/"index.json"
    content = json.dumps(record, ensure_ascii=False, indent=1).encode("utf8")
    if output.exists() and output.read_bytes() != content:
        raise FileExistsError(output)
    if not output.exists():
        with tempfile.TemporaryDirectory(dir=a.output) as tmp:
            staged = Path(tmp) / output.name
            staged.write_bytes(content)
            publish_new(staged, output)


if __name__ == "__main__":
    main()
