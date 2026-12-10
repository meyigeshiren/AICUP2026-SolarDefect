"""Replay the audited classifier decisions and verify the original payload byte for byte."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile

from rule_reason_candidate import best_sentences


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def restore(reference, report, matrix):
    audit = json.loads(report.read_bytes())
    audit = audit.get("model_provenance", audit)
    base, mat = reference.read_bytes(), matrix.read_bytes()
    if sha(base) != audit["input_sha256"]["v70"] or sha(mat) != audit["input_sha256"]["matrix"]:
        raise ValueError("Reference or reason-matrix digest disagrees with the audit")
    pred = json.loads(base)
    sentences = best_sentences(json.loads(mat)["matrix"])
    for site in audit["sites"].values():
        for frame, i, rule, _ in site["promotions"]:
            obj = pred[frame][i]
            if obj["label"] != "solar_panel":
                raise ValueError(f"Promotion mismatch in {frame}[{i}]")
            pred[frame][i] = {"label": "hotspot", "points": obj["points"], "reason": sentences[rule]}
        for frame, i, _ in site["demotions"]:
            obj = pred[frame][i]
            if obj["label"] != "hotspot":
                raise ValueError(f"Demotion mismatch in {frame}[{i}]")
            pred[frame][i] = {"label": "solar_panel", "points": obj["points"]}
    raw = json.dumps(pred, ensure_ascii=False, allow_nan=False).encode("utf-8")
    if sha(raw) != audit["would_be_sha256"]:
        raise ValueError("Replayed decisions differ from the original all-model inference")
    return raw


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("reference", "audit", "matrix", "out"):
        parser.add_argument("--" + arg, required=True, type=Path)
    args = parser.parse_args()
    raw = restore(args.reference, args.audit, args.matrix)
    from merge_dual_payload import publish_new
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as temp:
        staged = Path(temp) / "verified.json"
        staged.write_bytes(raw)
        publish_new(staged, args.out)
    print(sha(raw), args.out)
