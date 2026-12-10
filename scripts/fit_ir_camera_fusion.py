"""Calibrate two thermal panel classifiers on labeled camera photographs, holding out whole photos."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.preprocessing import StandardScaler

from eval_ir_detected_cutpoints import top_count
from eval_real_ir_palette import camera_scores
from infer import ModuleClassifier
from score_ir_detector_crops import digest


def features(frames, legacy, expert):
    frames = np.asarray(frames)
    probs = np.column_stack((legacy, expert)).astype(float)
    if not np.isfinite(probs).all() or (probs < 0).any() or (probs > 1).any() or len(frames) != len(probs):
        raise ValueError("Expected matched frame IDs and finite probabilities")
    probs = np.clip(probs, 1e-6, 1 - 1e-6)
    logits = np.log(probs / (1 - probs))
    relative = np.empty_like(logits)
    for frame in np.unique(frames):
        ids = frames == frame
        relative[ids] = logits[ids] - np.median(logits[ids], axis=0)
    return np.column_stack((logits, relative))


def predict(head, x):
    score = ((x - head["mean"]) / head["scale"]) @ np.asarray(head["coef"]) + head["intercept"]
    return 1 / (1 + np.exp(-np.clip(score, -80, 80)))


def fit(x, y):
    if len(np.unique(y)) < 2:
        raise ValueError("Training requires both labeled classes")
    scaler = StandardScaler().fit(x)
    model = LogisticRegression(C=1.0, max_iter=400).fit(scaler.transform(x), y)
    head = dict(mean=scaler.mean_.tolist(), scale=scaler.scale_.tolist(), coef=model.coef_[0].tolist(),
                intercept=float(model.intercept_[0]))
    p, r, t = precision_recall_curve(y, predict(head, x))
    f = 2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-12)
    head["threshold"] = float(t[np.argmax(f)])
    return head


def metrics(y, prob, calls):
    y, calls = np.asarray(y, dtype=bool), np.asarray(calls, dtype=bool)
    tp = int((y & calls).sum())
    return {"AP": float(average_precision_score(y, prob)), "tp": tp, "fp": int(calls.sum())-tp,
            "fn": int(y.sum())-tp, "count": int(calls.sum()), "F1": 2*tp/max(1, int(y.sum()+calls.sum()))}


def read_camera(path, models):
    blocks = camera_scores(path, models)
    frames = np.concatenate([np.repeat(key, len(values)) for key, values in blocks.items()])
    y, old, ext = np.concatenate(list(blocks.values())).T
    return frames, y.astype(bool), old, ext, features(frames, old, ext)


def evaluation(camera, other, rate):
    frames, y, old, ext, x = camera
    count = round(len(x) * rate)
    proc = {}
    for name, score in (("five_models", old), ("external_expert", ext)):
        proc[name] = metrics(y, score, top_count(score, count))
    columns = {"fusion": [0,1,2,3], "five_only": [0,2], "expert_only": [1,3]}
    probabilities = {name:np.empty(len(x)) for name in columns}
    calls = {name:np.zeros(len(x), dtype=bool) for name in columns}
    split = []
    for photos in np.array_split(np.unique(frames), 4):
        held = np.isin(frames, photos)
        cuts = {}
        for name, cols in columns.items():
            head = fit(x[~held][:,cols], y[~held])
            score = predict(head, x[held][:,cols])
            probabilities[name][held] = score
            calls[name][held] = score >= head["threshold"]
            cuts[name] = head["threshold"]
        split.append({"heldout":photos.tolist(), "train_positives":int(y[~held].sum()), "thresholds":cuts})
    for name, score in probabilities.items():
        prefix = "held_photo" if name == "fusion" else name
        proc[prefix+"_fixed_count"] = metrics(y, score, top_count(score, count))
        proc[prefix+"_auto_count"] = metrics(y, score, calls[name])
    source = fit(other[4], other[1])
    cross = predict(source, x)
    proc["other_camera_fixed_count"] = metrics(y, cross, top_count(cross, count))
    proc["other_camera_auto_count"] = metrics(y, cross, cross >= source["threshold"])
    return {"frames": len(np.unique(frames)), "modules": len(y), "positives": int(y.sum()), "folds": split,
            "metrics": proc, "deployment_head": fit(x,y)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "legacy", "raptor", "views", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    a = parser.parse_args()
    paths = {m: a.legacy / m / "IR_all.pt" for m in ("tiny0","tiny1","tiny2","small0","small1")}
    paths.update({f"raptor{i}": a.raptor / f"seed{i}/IR_all.pt" for i in range(3)})
    hashes = {m:digest(p) for m,p in paths.items()}
    scores = json.loads(a.views.read_bytes())["models"]
    if any(hashes[m] != scores[m]["sha256"] for m in paths if not m.startswith("raptor")):
        raise ValueError("Archived five-model source differs")
    models = {m:ModuleClassifier(path, "IR") for m,path in paths.items()}
    cameras = {name:read_camera(a.data / sub, models) for name,sub in (("gray","dataset_1"),("palette","dataset_2"))}
    result = {k:evaluation(cameras[k], cameras[other], rate) for k,other,rate in
              (("gray","palette",143/11791),("palette","gray",1264/16447))}
    with a.out.open("x", encoding="utf8") as stream:
        json.dump({"weights":hashes, "cameras":result}, stream, indent=1, allow_nan=False)
    for camera, entry in result.items():
        print(camera, entry["metrics"], flush=True)


if __name__ == "__main__":
    main()
