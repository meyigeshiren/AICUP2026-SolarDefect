"""Map confidence from the production ensemble onto exact V77 detector polygons."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path


def map_scores(reference, source, probabilities):
    result = {}
    counts = Counter()
    for frame, rows in reference.items():
        if "/IR/" not in frame:
            continue
        by_polygon = {}
        for index, row in enumerate(source[frame]):
            key = tuple(map(tuple, row["points"]))
            if key in by_polygon:
                raise ValueError(f"Repeated source polygon in {frame}")
            by_polygon[key] = probabilities[frame].get(str(index))
        scores = {}
        for index, row in enumerate(rows):
            score = by_polygon.get(tuple(map(tuple, row["points"])))
            value = 0.5
            if score is not None:
                if not math.isfinite(score) or not 0 <= score <= 1:
                    raise ValueError(f"Invalid score at {frame}[{index}]")
                if row["label"] == "hotspot" and score >= 0.9:
                    value = score
                    counts["positive"] += 1
                elif row["label"] == "solar_panel" and score <= 0.1:
                    value = score
                    counts["negative"] += 1
            scores[str(index)] = value
        result[frame] = scores
    return result, counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "source", "scores", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    inputs = [json.loads(path.read_bytes()) for path in (args.reference, args.source, args.scores)]
    scores, counts = map_scores(*inputs)
    with args.out.open("x", encoding="utf8") as stream:
        json.dump(scores, stream, separators=(",", ":"), allow_nan=False)
    print(dict(counts))
