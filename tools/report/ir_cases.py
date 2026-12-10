"""Pick held-out (LOSO) IR hotspot success/failure frames from the replayed consistency rule and render them."""
import argparse, json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np, cv2
ROOT = Path.cwd()
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
import eval_ir_consistency as E
from diag_common import load_groups, load_train_gt, frame_id
from diag_oof_audit import cause_of
from evaluate import match, to_poly
from irnorm import ir_to_gray
from thermal import module_features
from rule_reason_candidate import cause as rule_cause, best_sentences

p = argparse.ArgumentParser()
p.add_argument("--r", type=Path, required=True)
p.add_argument("--out", type=Path, required=True)
a = p.parse_args()
args = argparse.Namespace(scores=a.r / "loso/scores", runs=a.r / "runs", prior=a.r / "prior", seeds=E.SEEDS)
train = ROOT / "data/9_16_train_set/train"
groups = load_groups(ROOT / "data/supplement/SolarDefectDataset_supplement/train_groups.csv")
gt = load_train_gt("IR", root=train)
eo_gt = load_train_gt("EO", root=train)
pairs = json.loads((a.r / "pairs_train.json").read_bytes())
sent = best_sentences(json.loads((a.r / "test/reason_matrix.json").read_bytes())["matrix"])
a.out.mkdir(parents=True, exist_ok=True)
summary = {}
for site in E.HOT_SITES:
    truth = {k: v for k, v in gt.items() if groups[frame_id(k)] == site}
    rows, arrays, tracks, _ = E.verified_inputs(args, site, truth, pairs)
    adapted, self_m, mixed_m, switches, _ = E.route(*arrays, tracks)
    s = 0
    geometric = bool(switches[s][E.PRIMARY])
    mask = mixed_m[s] if geometric else self_m[s]
    # Score that the routed decision actually thresholds: geometric mean with the base model, or the self-trained mean.
    base_p = arrays[0].mean(axis=2, dtype=np.float32).astype(float)
    score = np.sqrt(base_p[s] * adapted[s]) if geometric else adapted[s]
    pred = defaultdict(list)
    for i in np.flatnonzero(mask):
        key, _, obj = rows[i]
        pred[key].append(dict(obj, prob=float(score[i])))
    frames = []
    for key, ann in truth.items():
        g = [o for o in ann if o["label"] == "hotspot"]
        pk = pred.get(key, [])
        m = match([to_poly(o["points"]) for o in g], [to_poly(o["points"]) for o in pk]) if g and pk else []
        tp = len(m); fn = len(g) - tp; fp = len(pk) - tp
        frames.append(dict(key=key, gt=len(g), tp=tp, fn=fn, fp=fp, pairs=m))
    summary[site] = dict(route="geometric" if geometric else "self",
                         score="sqrt(base*self)" if geometric else "self (Tiny/Small mean)",
                         frames=len(frames), tp=sum(f["tp"] for f in frames), fp=sum(f["fp"] for f in frames),
                         fn=sum(f["fn"] for f in frames),
                         clean=[f["key"] for f in frames if f["tp"] >= 1 and f["fp"] == 0 and f["fn"] == 0][:8],
                         fail=sorted([f for f in frames if f["fn"] + f["fp"] > 0], key=lambda f: -(f["fn"] + f["fp"]))[:6])
    # render all candidate frames
    for f in frames:
        if f["key"] not in summary[site]["clean"] and f not in summary[site]["fail"]:
            continue
        name = Path(f["key"]).name
        img = cv2.imread(str(train / "IR/image" / name))
        gray = ir_to_gray(img)
        vis = img.copy()
        g = [o for o in truth[f["key"]] if o["label"] == "hotspot"]
        pk = pred.get(f["key"], [])
        matched_g = {i for i, _ in f["pairs"]}; matched_p = {j for _, j in f["pairs"]}
        gt_of_pred = {j: i for i, j in f["pairs"]}
        eo_key = f["key"].replace("/IR/", "/EO/")
        eo_crack = any(o["label"] == "crack" for o in eo_gt.get(eo_key, []))
        texts = []
        feats = module_features(gray, [o["points"] for o in pk]) if pk else []
        for j, o in enumerate(pk):
            pts = np.array(o["points"], dtype=np.int32)
            col = (0, 200, 255) if j in matched_p else (0, 0, 255)
            cv2.polylines(vis, [pts], True, col, 2)
            c = rule_cause(feats[j][2], feats[j][3], feats[j][4], eo_crack) if len(feats) else "?"
            t = dict(kind="TP" if j in matched_p else "FP", prob=o["prob"], cause=c, sentence=sent.get(c))
            if j in gt_of_pred:  # per-instance GT cause and sentence of the matched hotspot
                go = g[gt_of_pred[j]]
                t.update(gt_cause=cause_of(go), gt_reason=go.get("reason"))
            texts.append(t)
        for i, o in enumerate(g):
            pts = np.array(o["points"], dtype=np.int32)
            cv2.polylines(vis, [pts], True, (0, 255, 0) if i in matched_g else (255, 0, 0), 1 if i in matched_g else 2)
            if i not in matched_g:
                texts.append(dict(kind="FN", cause=cause_of(o), gt_reason=o.get("reason")))
        cv2.imwrite(str(a.out / f"{site}_{name}"), np.concatenate([img, vis], axis=1))
        f["texts"] = texts; f["gt_reasons"] = sorted({o.get("reason") for o in g})
    for f in summary[site]["fail"]:
        f.pop("pairs", None)
    summary[site]["details"] = {Path(f["key"]).name: {k: v for k, v in f.items() if k != "pairs"}
                                for f in frames if "texts" in f}
(a.out / "cases.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
for site, v in summary.items():
    print(site, v["route"], "tp", v["tp"], "fp", v["fp"], "fn", v["fn"], "clean", len(v["clean"]), "fail", [(Path(f["key"]).name, f["fn"], f["fp"]) for f in v["fail"]])
