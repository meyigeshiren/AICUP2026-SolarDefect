"""Audit complete replacement by the gray-input panel student on real unlabeled V77 palette frames."""
import argparse
from collections import Counter
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from eval_ir_consistency import physical_agreement, registered_tracks
from eval_ir_detected_cutpoints import top_count
from eval_ir_field_border import V77_SHA
from eval_ir_sliced_cameras import proposals, scores_for
from expand_ir_photo_pairs import merged_pairs
from evaluate import match, to_poly
from infer import ModuleClassifier
from rootcause import categorize
from score_ir_detector_crops import digest


def main():
    from ultralytics import YOLO

    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("v77", "views", "clusters", "pairs", "images", "student", "legacy", "external", "out"):
        ap.add_argument("--" + k, type=Path, required=True)
    ap.add_argument("--extra-pairs", type=Path)
    args = ap.parse_args()
    if args.out.exists():
        ap.error("Choose a fresh result file")
    if not torch.cuda.is_available():
        raise RuntimeError("Use the lab GPU")
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    data, views, clusters, external = [json.loads(p.read_bytes()) for p in
        (args.v77, args.views, args.clusters, args.external)]
    pairs = merged_pairs(args.pairs, args.extra_pairs, "test")
    if digest(args.v77) != V77_SHA or digest(args.student) != external["student_sha256"]:
        raise ValueError("Wrong incumbent or student weights")
    names = ("tiny0", "tiny1", "tiny2", "small0", "small1")
    models = {}
    for name in names:
        path = args.legacy / name / "IR_all.pt"
        if digest(path) != views["models"][name]["sha256"]:
            raise ValueError("Production classifier differs")
        models[name] = ModuleClassifier(path, "IR")
    student = YOLO(str(args.student))
    frames = {k: objects for k, objects in data.items() if "/IR/" in k and clusters["palette"][Path(k).name]}
    alt, rows, scores, old_rows, old_scores, paired = {}, [], [], [], [], []
    for key, objects in sorted(frames.items()):
        image = cv2.imread(str(args.images / Path(key).name))
        if image is None:
            raise FileNotFoundError(key)
        h, w = image.shape[:2]
        rendered = cv2.cvtColor(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
        current = proposals(student, rendered, [(0, 0, w, h)], image.max(axis=2) > 8)
        alt[key] = current
        p = scores_for({"student": current}, image, models)["student"]
        valid = {tuple(map(tuple, obj["points"])): obj["scores"] for obj in views["frames"][key] if obj["scores"]}
        old = []
        for i, obj in enumerate(objects):
            token = tuple(map(tuple, obj["points"]))
            if token not in valid:
                if obj["label"] == "hotspot":
                    raise ValueError("Unscored incumbent hotspot")
                continue
            old.append((i, obj))
            member_scores = valid.pop(token)
            old_scores.append(np.mean([member_scores[n] for n in names]))
        if valid:
            raise ValueError(f"Unmatched V77 score identities in {key}")
        matched = match([to_poly(o["points"]) for _, o in old], [to_poly(o["points"]) for o in current])
        paired.extend((len(old_rows) + i, len(rows) + j) for i, j in matched)
        old_rows.extend((key, i, obj) for i, obj in old)
        rows.extend((key, j, obj) for j, obj in enumerate(current))
        scores.extend(p)
    reference = np.array([obj["label"] == "hotspot" for _, _, obj in old_rows])
    k = int(reference.sum())
    if not np.array_equal(top_count(np.asarray(old_scores), k), reference):
        raise ValueError("Original score ranking did not reproduce every V77 palette decision")
    calls = top_count(np.asarray(scores), k)
    stable = [(i, j) for i, j in paired if reference[i] and calls[j]]
    aligned_old = {i for i, _ in paired}
    retained = {i for i, _ in stable}
    paired_new = {j for _, j in paired}
    missing = [i for i in np.flatnonzero(reference) if i not in aligned_old]
    lost_by_score = [i for i in np.flatnonzero(reference) if i in aligned_old and i not in retained]
    changed_new = [j for j in np.flatnonzero(calls) if j not in paired_new]
    def reasons(indices):
        return dict(Counter(categorize("hotspot", old_rows[i][2]["reason"]) for i in indices))
    track, coverage = registered_tracks(alt, rows, pairs)
    agreement, positive_tracks = physical_agreement(calls, track)
    old_track, old_coverage = registered_tracks(frames, old_rows, pairs)
    old_agreement, old_positive_tracks = physical_agreement(reference, old_track)
    physical_confirmed = set()
    for ids in track:
        if calls[ids].sum() >= 2:
            physical_confirmed.update(int(j) for j in ids if calls[j])
    old_index = {int(i): ids for ids in old_track for i in ids}
    support = Counter()
    for i in missing + lost_by_score:
        if i not in old_index:
            support["no_registered_photo"] += 1
            continue
        elsewhere = old_index[i][old_index[i] != i]
        yes = int(reference[elsewhere].sum())
        state = "all_other_views_positive" if yes == len(elsewhere) else ("all_other_views_negative" if yes == 0 else "mixed")
        support[state] += 1
    report = {"sources": {n: digest(getattr(args, n)) for n in ("v77", "views", "clusters", "pairs", "student", "external")},
        "palette_frames": len(frames), "incumbent_panels": len(old_rows), "student_panels": len(rows),
        "matched_panels": len(paired), "count_per_method": k, "preserved_hotspot_matches": len(stable),
        "lost_geometry_count": len(missing), "lost_geometry_reasons": reasons(missing),
        "lost_rank_count": len(lost_by_score), "lost_rank_reasons": reasons(lost_by_score),
        "new_hotspots_without_incumbent_panel": len(changed_new),
        "new_hotspots_confirmed_on_second_student_photo": len(set(changed_new) & physical_confirmed),
        "positive_view_agreement": {"old": old_agreement, "student": agreement},
        "positive_tracks": {"old": old_positive_tracks, "student": positive_tracks},
        "coverage": {"old": old_coverage, "student": coverage},
        "extra_pairs_sha256": digest(args.extra_pairs) if args.extra_pairs else None,
        "v77_view_support_for_lost_calls": dict(support)}
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=1, allow_nan=False)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
