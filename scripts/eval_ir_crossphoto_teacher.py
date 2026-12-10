"""Distil a frozen hotspot teacher into a DINOv2 linear head across disjoint real photo components."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import tempfile

import cv2
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

from diag_common import frame_id, load_groups, load_train_gt
from diag_oof_audit import HOT_SITES
from eval_ir_camera_colormap import PALETTE_MODELS
from eval_ir_consistency import PRIMARY, SEEDS, physical_agreement, registered_tracks, route, score_calls, verified_inputs
from eval_ir_detected_cutpoints import top_count
from eval_ir_field_border import V77_SHA
from eval_ir_neighbor_guard import rows_with_truth
from eval_ir_normal_sites import replicated_tracks
from expand_ir_photo_pairs import merged_pairs
from fit_ir_camera_palette import split_photos
from ir_neighbor_evidence import PINNED, encode, load_encoder, reference_rows, row_digest
from ir_method_outputs import write_methods
from merge_dual_payload import publish_new
from rootcause import categorize
from score_ir_detector_crops import digest
from verify_submission_guard import run as submission_guard


def balanced_source(rows):
    labels = np.array([r[4] != "normal" for r in rows])
    weights = np.zeros(len(labels))
    # Every source defect contributes. Equalize defect causes and equalize the negative sites.
    for positive in (False, True):
        ids = np.flatnonzero(labels == positive)
        types = [rows[i][4] if positive else rows[i][3] for i in ids]
        counts = Counter(types)
        weights[ids] = [labels.sum() / (len(counts) * counts[name]) for name in types]
    if not labels.any() or labels.all():
        raise ValueError("Both labeled source classes are required")
    return labels, weights


def photo_partition(frames, rows, pairs):
    parts = split_photos([Path(k).name for k in frames], pairs)
    assignments = {name: i for i, group in enumerate(parts) for name in group}
    return np.asarray([assignments[Path(k).name] for k, _, _ in rows]), [len(g) for g in parts]


def cross_site_photos(site, groups, pairs):
    """Return both sides of all known photo components that cross this site's supervised split."""
    graph = defaultdict(set)
    seeds = set()
    for p in pairs:
        if not p["H"]:
            continue
        a, b = p["a"], p["b"]
        sa, sb = groups[Path(a).stem], groups[Path(b).stem]
        graph[a].add(b)
        graph[b].add(a)
        if (sa == site) != (sb == site):
            seeds.update((a, b))
    stack = list(seeds)
    connected = set(stack)
    while stack:
        neighbors = graph[stack.pop()] - connected
        connected.update(neighbors)
        stack.extend(neighbors)
    target = {name for name in connected if groups[Path(name).stem] == site}
    return target, connected - target


def pseudo_samples(calls, tracks, parts, fit_part, source_positives):
    groups = {False: [], True: []}
    for ids in tracks:
        if len(ids) < 2 or not np.all(parts[ids] == parts[ids[0]]):
            raise ValueError("A registered module crosses the held-out photographs")
        if parts[ids[0]] == fit_part and np.all(calls[ids] == calls[ids[0]]):
            groups[bool(calls[ids[0]])].append(ids)
    masses = min(source_positives, len(groups[True]))
    ids, labels, weights = [], [], []
    if all(groups.values()):
        for positive in (False, True):
            for track in groups[positive]:
                ids.extend(track)
                labels.extend([positive] * len(track))
                weights.extend([masses / (len(groups[positive]) * len(track))] * len(track))
    if len(ids) != len(set(ids)):
        raise ValueError("An observation belongs to more than one module")
    counts = {"positive_tracks": len(groups[True]), "negative_tracks": len(groups[False]),
              "positive_views": sum(map(len, groups[True])), "negative_views": sum(map(len, groups[False])),
              "effective_mass_per_class": masses if len(ids) else 0}
    return np.asarray(ids, dtype=int), np.asarray(labels, dtype=bool), np.asarray(weights), counts


def fit_head(x, y, weights):
    return LogisticRegression(C=4., max_iter=300, solver="lbfgs").fit(x, y, sample_weight=weights)


def crossfit(source, y, weights, query, teacher, tracks, parts, source_scores):
    scores = source_scores.copy()
    reports = []
    for fit_part in (0, 1):
        ids, labels, sample_weights, report = pseudo_samples(teacher, tracks, parts, fit_part, int(y.sum()))
        test = parts != fit_part
        if len(ids):
            model = fit_head(np.concatenate([source, query[ids]]), np.concatenate([y, labels]),
                             np.concatenate([weights, sample_weights]))
            scores[test] = model.decision_function(query[test])
        reports.append(dict(report, fit_half=fit_part, held_out_rows=int(test.sum())))
    return scores, reports


def selections(teacher, scores, source_only, tracks, controls=False):
    count = int(teacher.sum())
    best = top_count(scores, count)
    broad = top_count(scores, 2 * count)
    supported = np.zeros(len(teacher), dtype=bool)
    unanimous = np.zeros(len(teacher), dtype=bool)
    at_least_two = np.zeros(len(teacher), dtype=bool)
    for ids in tracks:
        if len(ids) < 2:
            continue
        others = teacher[ids].sum() - teacher[ids].astype(int)
        supported[ids] = others >= 1
        unanimous[ids] = others == len(ids) - 1
        at_least_two[ids] = others >= 2
    keep = teacher & (broad | supported)
    result = {"teacher": teacher, "source_same_count": top_count(source_only, count),
              "crossphoto_same_count": best, "crossphoto_veto": keep,
              "crossphoto_veto_and_supported_add": keep | (best & supported)}
    if controls:
        abundant = replicated_tracks(teacher, tracks) >= 2
        result.update(source_veto=teacher & (top_count(source_only, 2 * count) | supported),
                      crossphoto_add_only=teacher | (best & supported),
                      other_views_unanimous=teacher | unanimous,
                      two_other_views_unanimous=teacher | (unanimous & at_least_two),
                      site_routed=(teacher if abundant else keep) | (best & supported))
    return result


def evaluate_labeled(truth, rows, calls):
    _, previous = score_calls(truth, rows, calls["teacher"])
    result = {}
    for name, mask in calls.items():
        stats, hits = score_calls(truth, rows, mask)
        result[name] = dict(stats.row(), lost=sorted(previous - hits), gained=sorted(hits - previous))
    return result


def evaluate_unlabeled(official, calls, tracks):
    base = calls["teacher"]
    result = {}
    for name, mask in calls.items():
        dropped = np.flatnonzero(base & ~mask)
        agreement, positive_tracks = physical_agreement(mask, tracks)
        result[name] = {"calls": int(mask.sum()), "demoted": len(dropped), "promoted": int((~base & mask).sum()),
                        "demoted_anchor_causes": dict(Counter(categorize("hotspot", official[i]["reason"]) for i in dropped)),
                        "positive_view_agreement": agreement, "positive_tracks": positive_tracks}
    return result


def audit_promotions(anchor, rows, calls, original, selected, tracks, reference, clusters, test_list,
                     min_other_photos=1, export=None):
    """Copy a reason only when supporting source photos agree, then run the full file guard in scratch."""
    if np.any(original & ~selected):
        raise ValueError("This replay is defined for an additive route")
    by_id = {i: group for group in tracks for i in group}
    source_ids = {id(calls[i]) for i in np.flatnonzero(original)}
    targets = np.flatnonzero(selected & ~original)
    target_ids = {id(calls[i]) for i in targets}
    if len(target_ids) != len(targets) or target_ids & source_ids:
        raise ValueError("Ambiguous V77 polygon identity")
    counts = Counter()
    plans = []
    for i in targets:
        key, _, _ = rows[i]
        donors = [j for j in by_id[i] if original[j] and rows[j][0] != key]
        sentences = [calls[j]["reason"] for j in donors]
        if not sentences or calls[i]["label"] != "solar_panel":
            raise ValueError("Every upgrade must be a prior normal with independent positive evidence")
        if len({rows[j][0] for j in donors}) < min_other_photos:
            counts["deferred_limited_views"] += 1
            continue
        causes = {categorize("hotspot", sentence) for sentence in sentences}
        if len(causes) != 1:
            counts["deferred_conflicting_causes"] += 1
            continue
        # Tied wordings of the same cause use a deterministic sentence already present on a donor.
        freq = Counter(sentences)
        sentence = min(freq, key=lambda t: (-freq[t], t))
        plans.append((i, sentence))
        counts["added_" + next(iter(causes))] += 1
    for i, sentence in plans:
        calls[i].update(label="hotspot", reason=sentence)
    with tempfile.TemporaryDirectory(dir=export.parent if export else None) as directory:
        path = Path(directory) / "check.json"
        path.write_text(json.dumps(anchor, ensure_ascii=False, allow_nan=False), encoding="utf8")
        guard = submission_guard(path, reference, test_list, clusters)
        fingerprint = digest(path)
        if export:
            publish_new(path, export)
        return {"proposed_additions": int((selected & ~original).sum()), "applied": len(plans),
                "min_other_positive_photos": min_other_photos, "counts": dict(counts),
                "payload_sha256": fingerprint, "severity": guard.exit_code,
                "items": guard.items}


def run_fold(args, site, truth, groups, pairs, expanded, model, bank, bank_rows):
    rows, arrays, old_tracks, info = verified_inputs(args, site, truth, pairs)
    frames = json.loads((args.scores / (site + ".json")).read_bytes())["frames"]
    tracks, coverage = registered_tracks(frames, rows, expanded)
    parts, nframes = photo_partition(frames, rows, expanded)
    touched, external = cross_site_photos(site, groups, expanded) if args.routing_controls else (set(), set())
    select = [i for i, r in enumerate(bank_rows) if r[3] != site and Path(r[0]).name not in external]
    source = bank[select]
    source_rows = [bank_rows[i] for i in select]
    allowed = set(groups.values()) - {site}
    used = {r[3] for r in source_rows}
    if not used <= allowed or (not external and used != allowed):
        raise ValueError("Incorrect supervised source sites")
    y, weights = balanced_source(source_rows)
    query = encode(model, rows, args.train_root / "IR/image", args.batch).numpy()
    source_scores = fit_head(source, y, weights).decision_function(query)
    _, single, mixed, switches, _ = route(*arrays, old_tracks)
    gold, _ = rows_with_truth(truth, rows)
    seeds, masks = {}, []
    for s in SEEDS:
        teacher = mixed[s] if switches[s][PRIMARY] else single[s]
        student, reports = crossfit(source, y, weights, query, teacher, tracks, parts, source_scores)
        for half, entry in enumerate(reports):
            ids, label, _, _ = pseudo_samples(teacher, tracks, parts, half, int(y.sum()))
            entry["positive_views_matched_gt"] = int(gold[ids[label]].sum())
            entry["negative_views_matched_gt"] = int(gold[ids[~label]].sum())
        picked = selections(teacher, student, source_scores, tracks, args.routing_controls)
        masks.append(picked)
        seeds[s] = {"pseudo": reports, "methods": evaluate_labeled(truth, rows, picked)}
    voted = {k: np.sum([m[k] for m in masks], axis=0) >= 2 for k in masks[0]}
    site_summary = evaluate_labeled(truth, rows, voted)
    print(site, {k: (v["tp"], v["fp"]) for k,v in site_summary.items()}, flush=True)
    report = {"score_sha256": info["sha256"], "rows_sha256": row_digest(rows), "rows": len(rows),
              "train_by_cause": dict(Counter(r[4] for r in source_rows)), "photo_parts": nframes,
              "coverage": coverage, "seeds": seeds, "majority": site_summary}
    if args.routing_controls:
        report["known_cross_site_photos"] = {"source_removed": sorted(external), "target_exposed": sorted(touched),
                                            "fully_excluded_source_sites": sorted(allowed - used)}
        report["routed_changes"] = {sign: [[rows[i][0], rows[i][1], rows[i][2]["points"]] for i in np.flatnonzero(mask)]
                                    for sign, mask in (("add", voted["site_routed"] & ~voted["teacher"]),
                                                       ("drop", voted["teacher"] & ~voted["site_routed"]))}
        if touched:
            isolated = {k: v for k,v in truth.items() if Path(k).name not in touched}
            ok = np.asarray([k in isolated for k, _, _ in rows])
            report["outside_known_overlap"] = evaluate_labeled(isolated, [row for row, use in zip(rows, ok) if use],
                {k: voted[k][ok] for k in ("teacher", "site_routed", "other_views_unanimous", "two_other_views_unanimous")})
    return report


def run_palette(args, pairs, model, bank, bank_rows):
    if digest(args.v77) != V77_SHA:
        raise ValueError("Expected the scored V77 anchor")
    anchor, views, clusters = [json.loads(p.read_bytes()) for p in (args.v77, args.views, args.clusters)]
    frames = {k: items for k, items in sorted(views["frames"].items()) if clusters["palette"][Path(k).name]}
    rows, official, base_scores = [], [], []
    for k, items in frames.items():
        by_points = {tuple(map(tuple, o["points"])): o for o in anchor[k]}
        for i, obj in enumerate(items):
            if obj["scores"]:
                rows.append((k, i, obj))
                official.append(by_points[tuple(map(tuple, obj["points"]))])
                base_scores.append(np.mean([obj["scores"][m] for m in PALETTE_MODELS]))
    teacher = np.array([o["label"] == "hotspot" for o in official])
    if len(frames) != 200 or teacher.sum() != 1264 or not np.array_equal(teacher, top_count(np.array(base_scores), 1264)):
        raise ValueError("Five classifiers must reproduce every scored palette label")
    parts, nframes = photo_partition(frames, rows, pairs)
    tracks, coverage = registered_tracks(frames, rows, pairs)
    query = encode(model, rows, args.images, args.batch).numpy()
    y, weights = balanced_source(bank_rows)
    source_scores = fit_head(bank, y, weights).decision_function(query)
    scores, pseudo = crossfit(bank, y, weights, query, teacher, tracks, parts, source_scores)
    picked = selections(teacher, scores, source_scores, tracks, args.routing_controls)
    methods = evaluate_unlabeled(official, picked, tracks)
    if args.method_bank:
        write_methods(args.method_bank, args.v77, rows, teacher, picked)
    print("real palette", pseudo, methods, flush=True)
    result = {"rows": len(rows), "rows_sha256": row_digest(rows), "photo_parts": nframes, "coverage": coverage,
              "pseudo": pseudo, "methods": methods, "anchor_models": {m: views["models"][m]["sha256"] for m in PALETTE_MODELS}}
    if args.test_list:
        result["dry_run"] = audit_promotions(anchor, rows, official, teacher, picked["site_routed"], tracks, args.v77,
                                             args.clusters, args.test_list, args.min_other_photos, args.guarded_export)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cli = parser.add_subparsers(dest="mode", required=True)
    for mode, extra in (("folds", ("prior", "scores", "runs")), ("palette", ("views", "v77", "clusters", "images"))):
        sub = cli.add_parser(mode)
        for name in ("train-root", "groups", "pairs", "extra-pairs", "weights", "out", *extra):
            sub.add_argument("--" + name, type=Path, required=True)
        sub.add_argument("--batch", type=int, default=32)
        sub.add_argument("--routing-controls", action="store_true")
        if mode == "palette":
            sub.add_argument("--method-bank", type=Path, help="Export all independent model masks, including demotions")
            sub.add_argument("--test-list", type=Path, help="Validate a temporary add-only payload against V77")
            sub.add_argument("--min-other-photos", choices=(1, 2), type=int, default=1)
            sub.add_argument("--guarded-export", type=Path, help="Replay the historical consensus policy into a new file")
    args = parser.parse_args()
    if getattr(args, "test_list", None) and not args.routing_controls:
        parser.error("The temporary file audit requires --routing-controls")
    if getattr(args, "guarded_export", None) and (not args.test_list or args.guarded_export.exists()
                                                  or args.guarded_export.resolve() == args.out.resolve()):
        parser.error("A guarded export requires the official test list and a distinct unused path")
    if args.out.exists():
        parser.error("Choose a new report path")
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    args.seeds = SEEDS
    groups = load_groups(args.groups)
    truth = load_train_gt("IR", root=args.train_root)
    model = load_encoder(args.weights)
    bank_rows = reference_rows(truth, groups)
    bank = encode(model, bank_rows, args.train_root / "IR/image", args.batch).numpy()
    inputs = {k: digest(v) for k,v in vars(args).items() if isinstance(v, Path) and v.is_file() and k != "weights"}
    report = {"sources": inputs, "encoder_sha256": PINNED, "reference_sha256": row_digest(bank_rows),
              "reference_by_cause": dict(Counter(r[4] for r in bank_rows))}
    expanded = merged_pairs(args.pairs, args.extra_pairs, "train" if args.mode == "folds" else "test")
    if args.mode == "folds":
        pairs = json.loads(args.pairs.read_bytes())
        report["sites"] = {}
        for site in HOT_SITES:
            target = {k: v for k,v in truth.items() if groups[frame_id(k)] == site}
            report["sites"][site] = run_fold(args, site, target, groups, pairs, expanded, model, bank, bank_rows)
    else:
        report["palette"] = run_palette(args, expanded, model, bank, bank_rows)
    with args.out.open("x", encoding="utf8") as handle:
        json.dump(report, handle, indent=1, allow_nan=False)


if __name__ == "__main__":
    main()
