"""Find additional overlapping PV photos with shifted thumbnails and independent reciprocal EO/IR feature matches."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from diag_common import load_groups, load_train_gt
from diag_oof_audit import HOT_SITES
from eval_ir_consistency import registered_tracks
from evaluate import match, to_poly
from multiview_pairs import eo_full
from score_ir_detector_crops import digest


def merged_pairs(path, extra_path, mode):
    original = json.loads(path.read_bytes())
    if extra_path is None:
        return original
    extra = json.loads(extra_path.read_bytes())
    if extra["source_pairs_sha256"] != digest(path) or extra["mode"] != mode:
        raise ValueError("The extra pair list was built for different photographs")
    names = {tuple(sorted((row["a"], row["b"]))) for row in original if row["H"]}
    for row in extra["additional_pairs"]:
        pair = tuple(sorted((row["a"], row["b"])))
        if not row["H"] or pair[0] == pair[1] or pair in names:
            raise ValueError("Duplicate or invalid supplemental registration")
        names.add(pair)
    return original + extra["additional_pairs"]


def photograph(args):
    directory, name, eo = args
    im = cv2.imread(str(directory / name), cv2.IMREAD_GRAYSCALE)
    if im is None:
        raise FileNotFoundError(directory / name)
    # The old EO verifier used half-scale features in native 1920x1080 frames.
    if eo:
        im = cv2.resize(im, (960, 540), interpolation=cv2.INTER_AREA)
    else:
        im = cv2.equalizeHist(im)
    thumb = cv2.resize(im, (64, 36), interpolation=cv2.INTER_AREA)
    points, desc = cv2.SIFT_create(1600).detectAndCompute(im, None)
    xy = np.float32([p.pt for p in points]).reshape(-1, 2)
    return thumb, xy, desc


def shortlist(thumbs, neighbors, device):
    if len(thumbs) < 2:
        return set()
    x = torch.as_tensor(np.asarray(thumbs), dtype=torch.float32, device=device)
    n, h, w = x.shape
    sim = x.new_full((n, n), -1.)
    for dy in (-(h // 4), 0, h // 4):
        for dx in (-(w // 4), 0, w // 4):
            a = x[:, max(0, dy):h + min(0, dy), max(0, dx):w + min(0, dx)].flatten(1)
            b = x[:, max(0, -dy):h + min(0, -dy), max(0, -dx):w + min(0, -dx)].flatten(1)
            a = F.normalize(a - a.mean(1, keepdim=True), dim=1)
            b = F.normalize(b - b.mean(1, keepdim=True), dim=1)
            sim = torch.maximum(sim, a @ b.T)
    sim.fill_diagonal_(-2.)
    chosen = sim.topk(min(neighbors, n - 1), dim=1).indices.cpu().tolist()
    return {tuple(sorted((i, j))) for i, others in enumerate(chosen) for j in others}


def prepare(records, device):
    output = []
    for _, pts, desc in records:
        if desc is None:
            output.append((pts,None))
            continue
        d = torch.from_numpy(desc).to(device)
        root = (d / d.sum(1, keepdim=True).clamp_min(1e-9)).sqrt().half()
        output.append((pts, root))
    return output


def verify(left, right, minimum, hw):
    xy, a = left
    uv, b = right
    if a is None or b is None or min(len(a),len(b)) < minimum:
        return None
    similarity = a @ b.T
    ad, ai = torch.topk(similarity, 2, dim=1)
    bd, bi = torch.topk(similarity, 2, dim=0)
    ad, bd = 1-ad.float(), 1-bd.float()
    j = ai[:,0]
    idx = torch.arange(len(a), device=a.device)
    keep = ((bi[0,j] == idx) & (ad[:,0] < .75**2*ad[:,1]) & (bd[0,j] < .75**2*bd[1,j]))
    i = idx[keep].cpu().numpy()
    if len(i) < minimum:
        return None
    j = j[keep].cpu().numpy()
    src, dst = xy[i], uv[j]
    H, mask = cv2.findHomography(src, dst, cv2.USAC_MAGSAC, 3., maxIters=2500, confidence=.999)
    if H is None or not np.isfinite(H).all():
        return None
    inside = mask.ravel().astype(bool)
    count = int(inside.sum())
    if count < minimum or count < .5*len(i):
        return None
    h,w = hw
    source, target = src[inside], dst[inside]
    fraction = min(cv2.contourArea(cv2.convexHull(pts)) for pts in (source,target)) / (w*h)
    if fraction < .04:
        return None
    projected = cv2.perspectiveTransform(source[:,None,:], H)[:,0,:]
    err = float(np.median(np.linalg.norm(projected-target, axis=1)))
    corners = np.float32([[0,0],[w,0],[w,h],[0,h]])
    warp = cv2.perspectiveTransform(corners[:,None,:], H)
    ratio = cv2.contourArea(warp, oriented=True)/(h*w)
    if err > 1.5 or not cv2.isContourConvex(warp) or not .55 <= ratio <= 1.8:
        return None
    return H, count, err, fraction


def normalized_motion(H, wh):
    centers = np.float64([[.5, .5], [.35, .35], [.65, .35], [.35, .65], [.65, .65]])
    points = centers * wh
    moved = cv2.perspectiveTransform(points[:, None, :], np.float64(H))[:, 0, :]
    return moved / wh - centers


def motion_scale(pairs):
    eo, ir = [], []
    for p in pairs:
        if p.get("H_eo") and p.get("H"):
            eo.append(normalized_motion(p["H_eo"], (1920, 1080))[0])
            ir.append(normalized_motion(p["H"], (640, 512))[0])
    scale = np.ones(2)
    if eo:
        eo, ir = np.array(eo), np.array(ir)
        for axis in range(2):
            large = np.abs(eo[:, axis]) >= .04
            if large.sum() >= 5:
                scale[axis] = np.median(ir[large, axis] / eo[large, axis])
    return np.clip(scale, .5, 2.)


def motion_error(eo, ir, scale):
    flow = normalized_motion(eo, (1920, 1080)) * scale - normalized_motion(ir, (640, 512))
    return float(np.max(np.linalg.norm(flow, axis=1)))


def new_pairs(names, eo_dir, ir_dir, existing, device, exhaustive=False):
    old = {tuple(sorted((row["a"],row["b"]))) for row in existing if row["H"]}
    with ThreadPoolExecutor(max_workers=3) as pool:
        e = list(pool.map(photograph, [(eo_dir,n,True) for n in names]))
        g = list(pool.map(photograph, [(ir_dir,n,False) for n in names]))
    if exhaustive:
        candidates = combinations(range(len(names)), 2)
    else:
        candidates = sorted(shortlist([f[0] for f in e], 16, device) | shortlist([f[0] for f in g], 12, device))
    e, g = prepare(e, device), prepare(g, device)
    accepted = []
    counts = Counter()
    scale = motion_scale(existing) if exhaustive else None
    for a,b in candidates:
        if (names[a],names[b]) in old:
            continue
        counts["new_attempts"] += 1
        eo = verify(e[a], e[b], 22 if exhaustive else 70, (540,960))
        if eo is None:
            continue
        counts["eo_pass"] += 1
        ir = verify(g[a], g[b], 45 if exhaustive and eo[1] < 70 else 25, (512,640))
        if ir is None:
            continue
        record = {"a":names[a], "b":names[b], "eo_inliers":eo[1], "ir_inliers":ir[1],
            "H_eo":eo_full(eo[0]), "H":ir[0].tolist(), "median_error_eo_ir":[eo[2],ir[2]], "inlier_area_eo_ir":[eo[3],ir[3]]}
        if exhaustive:
            counts["both_pass"] += 1
            record["motion_error"] = motion_error(record["H_eo"], record["H"], scale)
            if record["motion_error"] > .04:
                continue
        accepted.append(record)
    if exhaustive:
        counts["old_pair_xy_motion_scale"] = scale.tolist()
    return accepted, dict(counts)


def annotation_agreement(frames, pairs):
    counts = Counter()
    inside = to_poly([[-5,-5],[645,-5],[645,517],[-5,517]])
    for row in pairs:
        a,b = (frames["test/IR/image/"+row[k]] for k in ("a","b"))
        H = np.asarray(row["H"])
        converted = [(i, to_poly(cv2.perspectiveTransform(np.float32(obj["points"])[:,None,:], H)[:,0,:].tolist()))
                     for i,obj in enumerate(a)]
        visible = [(i,q) for i,q in converted if q is not None and q.within(inside)]
        for x,y in match([q for _,q in visible],[to_poly(obj["points"]) for obj in b]):
            left, right = a[visible[x][0]]["label"], b[y]["label"]
            counts["matched_panel_pairs"] += 1
            if left == "hotspot" or right == "hotspot":
                counts["at_least_one_hot"] += 1
                counts["both_hot"] += int(left == right)
        counts["registered_photos"] += 1
    return dict(counts)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=["train","test"], required=True)
    for name in ("data", "pairs", "out"):
        p.add_argument("--"+name, required=True, type=Path)
    p.add_argument("--groups", type=Path)
    p.add_argument("--clusters", type=Path)
    p.add_argument("--v77", type=Path)
    p.add_argument("--exhaustive-from", type=Path,
                   help="Keep prior supplemental pairs and examine every remaining pair with a two-camera motion check")
    args = p.parse_args()
    if args.out.exists():
        p.error("Choose a fresh report file")
    if not torch.cuda.is_available():
        raise RuntimeError("Run GPU descriptor matching in the lab")
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    torch.set_num_threads(2)
    existing = merged_pairs(args.pairs, args.exhaustive_from, args.mode)
    if args.mode == "train":
        if not args.groups:
            p.error("Training requires the official group table")
        groups = load_groups(args.groups)
        sets = {s:sorted(k+".jpg" for k,g in groups.items() if g==s) for s in HOT_SITES}
        frames = load_train_gt("IR", root=args.data)
    else:
        if not args.clusters or not args.v77:
            p.error("Test requires V77 and virtual camera groups")
        from eval_ir_field_border import V77_SHA
        if digest(args.v77) != V77_SHA:
            raise ValueError("Expected the scored V77 input")
        clusters = json.loads(args.clusters.read_bytes())
        sets = {"palette":sorted(name for name, flag in clusters["palette"].items() if flag)}
        frames = json.loads(args.v77.read_bytes())
    report = {"mode":args.mode, "source_pairs_sha256":digest(args.pairs), "sites":{}, "additional_pairs":[]}
    if args.exhaustive_from:
        report["previous_extra_sha256"] = digest(args.exhaustive_from)
        report["additional_pairs"] = list(json.loads(args.exhaustive_from.read_bytes())["additional_pairs"])
    for group, names in sets.items():
        sub = {"test/IR/image/"+k:frames["test/IR/image/"+k] for k in names}
        lookup = set(names)
        old = [p for p in existing if p["H"] and p["a"] in lookup and p["b"] in lookup]
        accepted, counters = new_pairs(names, args.data/"EO/image", args.data/"IR/image", old, "cuda",
                                       exhaustive=args.exhaustive_from is not None)
        rows = [(k,i,o) for k,objs in sub.items() for i,o in enumerate(objs)]
        _, old_coverage = registered_tracks(sub, rows, old)
        _, combined_coverage = registered_tracks(sub, rows, old+accepted)
        item = {"photos":len(names), "added_pairs":len(accepted), "unchanged_existing":len(old),
                "retrieval":counters, "old_tracks":old_coverage, "combined_tracks":combined_coverage}
        if args.mode=="train":
            item["old_gt_agreement"] = annotation_agreement(sub, old)
            item["new_gt_agreement"] = annotation_agreement(sub, accepted)
        report["sites"][group] = item
        report["additional_pairs"].extend(accepted)
        print(group, item, flush=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(report,stream,indent=1,allow_nan=False)


if __name__ == "__main__":
    main()
