"""Local re-implementation of the official AI CUP 2026 SolarDefect scoring (author-kit_1012 README §5-8).

Usage:
    python src/evaluate.py --gt gt.json --pred pred.json [--no-text]

gt.json format: same as the submission, but each anomaly object carries an extra
"group" key (root-cause category). Categories and references are supplied with
--refs refs.json ({category: [ref sentences]}); without it, the GT's own reason
is the only reference, so F1_TEXT is only indicative.
"""
import argparse
import json
import math
import warnings
from collections import defaultdict

from shapely.geometry import Polygon, box
from shapely.ops import unary_union

CLASSES = ["solar_panel", "hotspot", "crack"]
ANOMALY = {"hotspot", "crack"}


def to_poly(points):
    if len(points) == 2:
        (x1, y1), (x2, y2) = points
        g = box(min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))
    else:
        g = Polygon(points)
    if not g.is_valid:
        g = g.buffer(0)
    return g if g.area > 0 else None


def iou(a, b):
    if a is None or b is None:
        return 0.0, 0.0
    inter = a.intersection(b).area
    if inter <= 0:
        return 0.0, 0.0
    return inter / (a.area + b.area - inter), inter


def tiou_image(gts, preds):
    """Return (sum r(g), sum s(p)) for one image, one class."""
    r_sum = 0.0
    for g in gts:
        best, best_inter = None, 0.0
        for p in preds:
            if g is None or p is None:
                continue
            inter = g.intersection(p).area
            if inter > best_inter:
                best, best_inter = p, inter
        if best is not None:
            r_sum += iou(g, best)[0] * best_inter / g.area

    scores, targets = [], []
    for p in preds:
        best_j, best_inter = None, 0.0
        if p is not None:
            for j, g in enumerate(gts):
                if g is None:
                    continue
                inter = p.intersection(g).area
                if inter > best_inter:
                    best_j, best_inter = j, inter
        if best_j is None:
            scores.append(0.0)
            targets.append(None)
            continue
        others = [gts[k] for k in range(len(gts)) if k != best_j and gts[k] is not None
                  and p.intersection(gts[k]).area > 0]
        o = 0.0
        if others:
            o = p.intersection(unary_union(others)).difference(gts[best_j]).area / p.area
        scores.append(iou(p, gts[best_j])[0] * (1 - o))
        targets.append(best_j)
    # duplicate suppression: keep highest s(p) per GT (first on tie)
    keep = {}
    for i, t in enumerate(targets):
        if t is None:
            continue
        if t not in keep or scores[i] > scores[keep[t]]:
            keep[t] = i
    s_sum = sum(scores[i] for i in keep.values())
    return r_sum, s_sum


def match(gts, preds):
    """Greedy one-to-one IoU>=0.5 matching. Returns list of (gt_idx, pred_idx)."""
    available = [(pi, p, p.bounds) for pi, p in enumerate(preds) if p is not None and not p.is_empty]
    cands = []
    for gi, g in enumerate(gts):
        if g is None or g.is_empty:
            continue
        left, top, right, bottom = g.bounds
        for pi, p, (x0, y0, x1, y1) in available:
            if x1 <= left or x0 >= right or y1 <= top or y0 >= bottom:
                continue
            v = iou(g, p)[0]
            if v >= 0.5:
                cands.append((-v, gi, pi))
    cands.sort()
    used_g, used_p, out = set(), set(), []
    for _, gi, pi in cands:
        if gi in used_g or pi in used_p:
            continue
        used_g.add(gi)
        used_p.add(pi)
        out.append((gi, pi))
    return out


class TextScorer:
    def __init__(self):
        from bert_score import BERTScorer
        self.scorer = BERTScorer(model_type="bert-base-chinese", num_layers=8, lang="zh",
                                 rescale_with_baseline=True)

    def score_many(self, reasons, refs_list):
        out = [0.0] * len(reasons)
        idx = [i for i, r in enumerate(reasons) if isinstance(r, str) and r.strip()]
        if not idx:
            return out
        _, _, F = self.scorer.score([reasons[i].strip() for i in idx], [refs_list[i] for i in idx],
                                    batch_size=64)
        for k, i in enumerate(idx):
            v = F[k].item()
            out[i] = v if math.isfinite(v) else 0.0
        return out


def evaluate(gt, pred, refs=None, text=True, scorer=None):
    if text and any(o["label"] in ANOMALY and not o.get("group")
                    for objects in gt.values() for o in objects):
        warnings.warn("GT lacks root-cause groups: treating each distinct reason as a category. "
                      "F1_TEXT and score are diagnostic only, not the official metric. "
                      "Use --infer-categories for an explicitly approximate grouped estimate.")
    images = list(gt.keys())
    R = defaultdict(float)
    S = defaultdict(float)
    n_gt = defaultdict(int)
    n_pred = defaultdict(int)
    matched = []  # (category, reason, refs)
    for img in images:
        g_objs = gt[img]
        p_objs = pred.get(img, [])
        for c in CLASSES:
            gs = [to_poly(o["points"]) for o in g_objs if o["label"] == c]
            ps = [to_poly(o["points"]) for o in p_objs if o["label"] == c]
            n_gt[c] += len(gs)
            n_pred[c] += len(ps)
            if gs and ps:
                r, s = tiou_image(gs, ps)
                R[c] += r
                S[c] += s
            if c in ANOMALY and text:
                g_full = [o for o in g_objs if o["label"] == c]
                p_full = [o for o in p_objs if o["label"] == c]
                for gi, pi in match(gs, ps):
                    cat = g_full[gi].get("group", g_full[gi].get("reason"))
                    rf = refs[cat] if refs else [g_full[gi]["reason"]]
                    matched.append((cat, p_full[pi].get("reason"), rf))
    f1c = {}
    for c in CLASSES:
        if n_gt[c] == 0 and n_pred[c] == 0:
            continue
        rc = R[c] / n_gt[c] if n_gt[c] else 0.0
        pc = S[c] / n_pred[c] if n_pred[c] else 0.0
        f1c[c] = 2 * rc * pc / (rc + pc) if rc + pc > 0 else 0.0
    f1_tiou = sum(f1c.values()) / len(f1c) if f1c else 0.0

    f1_text, per_cat = 0.0, {}
    if text:
        cats = set()
        for img in images:
            for o in gt[img]:
                if o["label"] in ANOMALY:
                    cats.add(o.get("group", o.get("reason")))
        if cats:
            scorer = scorer or TextScorer()
            s = scorer.score_many([m[1] for m in matched], [m[2] for m in matched])
            sums = defaultdict(list)
            for m, v in zip(matched, s):
                sums[m[0]].append(v)
            per_cat = {k: (sum(sums[k]) / len(sums[k]) if sums[k] else None, len(sums[k])) for k in cats}
            if all(per_cat[k][0] is not None and per_cat[k][0] > 0 for k in cats):
                raw = len(cats) / sum(1 / per_cat[k][0] for k in cats)
                f1_text = min(max((raw - 0.30) / 0.40, 0.0), 1.0)
    return {
        "score": 0.7 * f1_tiou + 0.3 * f1_text,
        "F1_TIoU": f1_tiou,
        "F1_TEXT": f1_text,
        **{f"TIoU_{c}": f1c.get(c, 0.0) for c in CLASSES},
        "per_category": per_cat,
        "n_matched": len(matched),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--refs")
    ap.add_argument("--no-text", action="store_true")
    ap.add_argument("--infer-categories", action="store_true",
                    help="infer cause groups from training text; official groups are private")
    ap.add_argument("--out", help="save metrics as JSON")
    a = ap.parse_args()
    gt = json.load(open(a.gt, encoding="utf-8"))
    pred = json.load(open(a.pred, encoding="utf-8"))
    refs = json.load(open(a.refs, encoding="utf-8")) if a.refs else None
    if a.infer_categories:
        from rootcause import categorize
        for objects in gt.values():
            for o in objects:
                if o["label"] in ANOMALY:
                    o["group"] = categorize(o["label"], o["reason"])
        warnings.warn("Cause groups are inferred, and reference sentences are local. "
                      "This text score cannot reproduce private official categories/references.")
    res = evaluate(gt, pred, refs, text=not a.no_text)
    if a.no_text:
        res["score_without_text"] = res.pop("score")
        res["F1_TEXT"] = None
    elif a.infer_categories or not refs:
        res["text_is_proxy"] = True
    if a.out:
        from pathlib import Path
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=2, default=str))
