"""Check the frozen three-seed IR routing rule on v70's virtual sites, including the submission guard."""
import argparse
import json
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from eval_ir_consistency import PRIMARY, RARE, SEEDS, registered_tracks, route
from rootcause import categorize
from rule_reason_candidate import best_sentences, cause
from score_ir_detector_crops import digest
from thermal import ir_to_gray, module_features
from verify_submission_guard import run as submission_guard

V70_SHA = "733af835f7e0d22019a2e34be0838beea4c3c51029687f430738a701fdc4dca9"
BASE = ("base", "base1", "base2")
TINY = ("tiny0", "tiny1", "tiny2")
SMALL = ("small0", "small1", "small2")


def read(path):
    return json.loads(path.read_bytes())


def verified_sites(views, submission, clusters, base_reference, self_reference):
    frames = views["frames"]
    ir = {k for k in submission if "/IR/" in k}
    sites = clusters["assign"]["IR"]
    if (set(frames) != ir or set(sites) != ir or set(sites.values()) != set(range(4))
            or views["raw_sha256"] != V70_SHA or views["expand_px"] != 0
            or views["held_out"] is not None or views["view_order"] != ["original", "horizontal_flip"]):
        raise ValueError("Test geometry, virtual-site assignment or view provenance mismatch")
    names = set(BASE + TINY + SMALL)
    if set(views["models"]) != names:
        raise ValueError("Expected a base, Tiny and Small checkpoint per seed")
    for arm, members in (("base", BASE), ("tiny", TINY), ("small", SMALL)):
        for s, name in enumerate(members):
            m = views["models"][name]
            if (m["seed"] != s or set(m["train_groups"]) != {f"G{i:02d}" for i in range(1, 13)}
                    or not m["checkpoint"].endswith("/IR_all.pt") or
                    ("small" if arm == "small" else "tiny") not in m["backbone"] or
                    (arm == "base" and (m["extra_index"] or m["mmd_weight"] != 0)) or
                    (arm != "base" and (not m["extra_index"] or m["mmd_weight"] != .01))):
                raise ValueError(f"Unexpected all-data checkpoint {name}")
    if set(base_reference) - ir or set(self_reference) - ir:
        raise ValueError("Extra reference frames")
    errors = {"base": 0., "self": 0.}
    rows = defaultdict(list)
    for k, objs in frames.items():
        ref_b, ref_s = base_reference.get(k, {}), self_reference.get(k, {})
        ids = {str(i) for i, obj in enumerate(objs) if obj["scores"]}
        if ids != set(ref_b) or ids != set(ref_s):
            raise ValueError(f"Test reference modules differ in {k}")
        for i, (obj, official) in enumerate(zip(objs, submission[k], strict=True)):
            if obj["points"] != official["points"]:
                raise ValueError(f"Different v70 polygon in {k}[{i}]")
            if not obj["scores"]:
                if official["label"] == "hotspot":
                    raise ValueError(f"Missing scores for v70 hotspot {k}[{i}]")
                continue
            if set(obj["scores"]) != names or set(obj["views"]) != names:
                raise ValueError(f"Incomplete test scores for {k}[{i}]")
            for name, p in obj["scores"].items():
                v = np.asarray(obj["views"][name], dtype=np.float32)
                if v.shape != (2,) or not np.all((v >= 0) & (v <= 1)) or abs(float(v.mean()) - p) > 1e-7:
                    raise ValueError(f"Invalid test views for {name} in {k}[{i}]")
            for arm, members, old in (("base", BASE, ref_b), ("self", TINY + SMALL[:2], ref_s)):
                combined = np.mean([obj["scores"][name] for name in members], dtype=np.float32)
                errors[arm] = max(errors[arm], abs(float(combined) - old[str(i)]))
            rows[sites[k]].append((k, i, obj))
    if max(errors.values()) > 1e-5:
        raise ValueError(f"Original ensemble probabilities do not reproduce: {errors}")
    return rows, errors


def predict_site(rows, frames, pairs):
    arrays = [np.array([[o["views"][name] for _, _, o in rows] for name in names], dtype=np.float32)
              for names in (BASE, TINY, SMALL)]
    tracks, coverage = registered_tracks(frames, rows, pairs)
    _, self_masks, mixed_masks, switches, evidence = route(*arrays, tracks)
    use_mix = [switches[s][PRIMARY] for s in SEEDS]
    votes = np.stack([mixed_masks[s] if use_mix[s] else self_masks[s] for s in SEEDS]).sum(0)
    hot = {(k, i) for (k, i, _), n in zip(rows, votes, strict=True) if n >= 2}
    self_votes = np.stack(self_masks).sum(0)
    self_only = {(k, i) for (k, i, _), n in zip(rows, self_votes, strict=True) if n >= 2}
    return hot, self_only, {"switch": use_mix, "evidence": evidence, "coverage": coverage,
                            "seed_hotspots": [int((mixed_masks[s] if use_mix[s] else self_masks[s]).sum()) for s in SEEDS],
                            "vote_histogram": np.bincount(votes, minlength=4).tolist()}


def switch_effect(submission, original, self_only, final):
    removed = self_only - final
    kept_out = original - self_only - final
    causes = lambda nodes: Counter(categorize("hotspot", submission[k][i].get("reason") or "")
                                   for k, i in nodes)
    return {"self_only_hotspots": len(self_only), "self_only_promotions": len(self_only - original),
            "self_only_demotions": len(original - self_only), "added_by_switch": len(final - self_only),
            "removed_by_switch": len(removed), "v70_removed_by_switch": causes(removed & original),
            "v70_absent_with_or_without_switch": causes(kept_out)}


def relabel_site(submission, expected, rows, root, eo, sentences):
    original = {(k, i) for k, i, _ in rows if submission[k][i]["label"] == "hotspot"}
    old_causes = Counter(categorize("hotspot", submission[k][i].get("reason") or "") for k, i in original)
    promoted, demoted = [], []
    last_key, image = None, None
    for k, i in sorted(expected - original):
        if k != last_key:
            raw = cv2.imread(str(root / k))
            if raw is None:
                raise FileNotFoundError(root / k)
            image, last_key = ir_to_gray(raw), k
        obj = submission[k][i]
        f = module_features(image, [obj["points"]])[0]
        eo_crack = any(x["label"] == "crack" for x in eo.get(k.replace("/IR/", "/EO/"), []))
        physics = cause(f[2], f[3], f[4], eo_crack)
        sentence = sentences[physics]
        promoted.append([k, i, physics, categorize("hotspot", sentence)])
        submission[k][i] = {"label": "hotspot", "points": obj["points"], "reason": sentence}
    for k, i in sorted(original - expected):
        obj = submission[k][i]
        demoted.append([k, i, categorize("hotspot", obj.get("reason") or "")])
        submission[k][i] = {"label": "solar_panel", "points": obj["points"]}
    inc = Counter(r[3] for r in promoted)
    dec = Counter(r[2] for r in demoted)
    return {"v70_hotspots": len(original), "new_hotspots": len(expected), "promotions": promoted,
            "demotions": demoted, "v70_causes": old_causes, "new_causes": old_causes + inc - dec,
            "promoted_sentence_causes": inc, "demoted_sentence_causes": dec,
            "promoted_rule_causes": Counter(r[2] for r in promoted)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("views", "v70", "loso", "clusters", "pairs", "base-reference", "self-reference",
                 "reason-eo", "matrix", "test-root", "test-list", "out"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--candidate", type=Path, help="publish via the official and strict geometry checks")
    p.add_argument("--official-kit", type=Path, help="directory with make_submission.py and test_images.csv")
    args = p.parse_args()
    if args.out.exists() or (args.candidate and (args.candidate.exists() or args.candidate == args.out)):
        p.error("Use new and distinct output paths")
    score = read(args.loso)
    if score["primary"] != PRIMARY or digest(args.v70) != V70_SHA:
        raise ValueError("LOSO method or reference identity mismatch")
    views, submission, clusters = read(args.views), read(args.v70), read(args.clusters)
    rows, errors = verified_sites(views, submission, clusters, read(args.base_reference), read(args.self_reference))
    pairs, eo, sentences = read(args.pairs), read(args.reason_eo), best_sentences(read(args.matrix)["matrix"])
    result = {}
    for site, proposals in sorted(rows.items()):
        frames = {k: v for k, v in views["frames"].items() if clusters["assign"]["IR"][k] == site}
        hot, self_only, info = predict_site(proposals, frames, pairs)
        original = {(k, i) for k, i, _ in proposals if submission[k][i]["label"] == "hotspot"}
        info["switch_effect"] = switch_effect(submission, original, self_only, hot)
        changes = relabel_site(submission, hot, proposals, args.test_root, eo, sentences)
        result[site] = dict(info, **changes, frames=len(frames), modules=len(proposals))
    payload = json.dumps(submission, ensure_ascii=False, allow_nan=False).encode("utf-8")
    with tempfile.TemporaryDirectory(dir=args.out.parent) as temp:
        probe = Path(temp) / "guard-input.json"
        probe.write_bytes(payload)
        guard = submission_guard(probe, args.v70, args.test_list, args.clusters)
        hypothetical_sha = digest(probe)
    lost_rare = sum(sum(r["demoted_sentence_causes"][c] for c in RARE) for r in result.values())
    report = {"method": PRIMARY, "seeds": SEEDS, "sites": result, "max_reference_score_difference": errors,
              "models": views["models"], "would_be_sha256": hypothetical_sha,
              "input_sha256": {k: digest(getattr(args, k)) for k in ("views", "v70", "loso", "clusters",
                              "pairs", "base_reference", "self_reference", "reason_eo", "matrix", "test_list")},
              "guard": {"exit_code": guard.exit_code, "items": guard.items}, "rare_demotions": lost_rare}
    data = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=1, sort_keys=True)
    with args.out.open("x", encoding="utf-8") as stream:
        stream.write(data)
    if args.candidate:
        from merge_dual_payload import build
        kit = args.official_kit or args.test_list.parent
        if digest(kit / "test_images.csv") != digest(args.test_list):
            raise ValueError("Official checker and replay must use the same test list")
        with tempfile.TemporaryDirectory(dir=args.out.parent) as temp:
            predictions = Path(temp) / "replayed.json"
            predictions.write_bytes(payload)
            build(argparse.Namespace(ir=predictions, eo=args.v70, reference=args.v70, kit=kit,
                                     matrix=args.matrix, test_root=args.test_root, clusters=args.clusters,
                                     provenance=args.out, out=args.candidate, lock_rare_reasons=False,
                                     manifest=args.candidate.with_suffix(".manifest.json")))
    for site, r in result.items():
        print(f"cluster {site}: switch={r['switch']}, {r['v70_hotspots']} -> {r['new_hotspots']},"
              f" promoted {len(r['promotions'])}, demoted {len(r['demotions'])}")
    print(f"Reference comparison severity {guard.exit_code}; removed rare predictions {lost_rare}")


if __name__ == "__main__":
    main()
