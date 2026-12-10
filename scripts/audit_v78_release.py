"""Compare all V78 records against their corresponding V77 records."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from evaluate import iou, to_poly
from rootcause import categorize


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compare(reference, candidate, palette):
    if reference.keys() != candidate.keys():
        raise ValueError("Image set changed")
    counts = Counter()
    moved = Counter()
    promoted = Counter()
    retained = Counter()
    lowest = {}
    for frame, original in reference.items():
        modality = frame.split("/")[1]
        region = modality
        if modality == "IR":
            region = "IR_palette" if palette[Path(frame).name] else "IR_gray"
        counts[region + "_frames"] += 1
        for index, (old, new) in enumerate(zip(original, candidate[frame], strict=True)):
            location = f"{frame}[{index}]"
            label = old["label"]
            counts["objects"] += 1
            if label != new["label"]:
                if (region, label, new["label"]) != ("IR_palette", "solar_panel", "hotspot"):
                    raise ValueError(f"Unexpected label change at {location}")
                if old["points"] != new["points"] or not new.get("reason"):
                    raise ValueError(f"Changed outline or absent reason on promotion at {location}")
                promoted[categorize("hotspot", new["reason"])] += 1
                continue
            if old.get("reason") != new.get("reason"):
                raise ValueError(f"Changed original sentence at {location}")
            if label != "solar_panel":
                retained[label] += 1
            if old["points"] == new["points"]:
                continue
            key = region + "_" + label
            moved[key] += 1
            if label != "solar_panel":
                cause = categorize(label, old["reason"])
                overlap, _ = iou(to_poly(old["points"]), to_poly(new["points"]))
                if overlap < 0.5 or cause in {"H_bypass", "H_cellcrack"}:
                    raise ValueError(f"Lost anomaly overlap or moved protected IR cause at {location}")
                lowest[key] = min(lowest.get(key, 1.0), overlap)
    return dict(counts=counts, original_anomalies_retained_with_sentence=retained,
                changed_outlines=moved, new_hotspots_by_cause=promoted,
                minimum_iou_to_original_for_changed_anomalies=lowest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "candidate", "clusters", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    palette = json.loads(args.clusters.read_bytes())["palette"]
    result = compare(json.loads(args.reference.read_bytes()), json.loads(args.candidate.read_bytes()), palette)
    result["sha256"] = {name: fingerprint(getattr(args, name)) for name in ("reference", "candidate", "clusters")}
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
