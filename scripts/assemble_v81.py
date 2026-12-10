"""Copy the complete original V77 IR and V78 EO frame records into V81."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rootcause import categorize


def load_source(path, expected):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"Wrong source file: {path}")
    return json.loads(raw)


def write_verified(path, raw):
    if path.exists():
        if path.read_bytes() != raw:
            raise FileExistsError(path)
    else:
        with path.open("xb") as stream:
            stream.write(raw)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("v77", "v78", "kit", "out", "manifest"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    prior_sha = "40e4a50ad29da4603a627ba688ad84f2d5bf3a0cc8b0d2dca4ff8c4e73c6c76a"
    recent_sha = "55a81c574d4174a28fafe1c3796f39b41af9863dec13a10d95112e7e561b9d8e"
    prior, recent = load_source(args.v77, prior_sha), load_source(args.v78, recent_sha)
    if prior.keys() != recent.keys():
        raise ValueError("Different input frame sets")
    candidate = {}
    frames, labels, causes = Counter(), Counter(), Counter()
    changes = defaultdict(Counter)
    for key in prior:
        modality = key.split("/")[1]
        source = {"IR":prior, "EO":recent}[modality]
        candidate[key] = source[key]
        frames[modality] += 1
        for row in candidate[key]:
            labels[row["label"]] += 1
            if row["label"] in ("crack", "hotspot"):
                causes[categorize(row["label"], row["reason"])] += 1
        diff = changes[modality]
        diff["frames_changed"] += prior[key] != recent[key]
        for old, new in zip(prior[key], recent[key], strict=True):
            diff["objects_changed"] += old != new
            if old["label"] != new["label"]:
                diff[old["label"] + "_to_" + new["label"]] += 1
            if old["points"] != new["points"]:
                diff["geometry_" + old["label"]] += 1
            if old.get("reason") != new.get("reason"):
                diff["reason_" + old["label"] + "_to_" + new["label"]] += 1
    if frames != {"IR":696, "EO":696}:
        raise ValueError("Incomplete camera records")
    raw = json.dumps(candidate, ensure_ascii=False, allow_nan=False).encode("utf8")
    with tempfile.TemporaryDirectory() as directory:
        check = Path(directory)/args.out.name
        check.write_bytes(raw)
        subprocess.run([sys.executable, str(args.kit/"make_submission.py"), "--check", str(check),
                        "--test-images", str(args.kit/"test_images.csv")], check=True)
        replay = json.loads(check.read_bytes())
        for key, rows in replay.items():
            if rows != (prior if "/IR/" in key else recent)[key]:
                raise ValueError(f"Output records differ at {key}")
    manifest = {"file":args.out.name, "sha256":hashlib.sha256(raw).hexdigest(),
                "inputs":{args.v77.name:prior_sha, args.v78.name:recent_sha},
                "frames_exact_to_source":frames, "labels":labels, "reason_category_proxy":causes,
                "v77_to_v78_reference_diff":changes, "official_format_exit":0}
    write_verified(args.out, raw)
    write_verified(args.manifest, (json.dumps(manifest, indent=2)+"\n").encode())
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
