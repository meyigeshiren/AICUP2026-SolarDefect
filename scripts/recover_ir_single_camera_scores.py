"""Recover only the Raptor expert's 1,362 annotated real-camera scores on lab CPU."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from crops import warp_module
from train_cls import make_model, preprocess


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("data", "controls", "raptor", "out"):
        p.add_argument("--" + field, type=Path, required=True)
    p.add_argument("--threads", default=6, type=int)
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    cv2.setNumThreads(1)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    controls = json.loads(args.controls.read_bytes())
    weights = controls["weights"]
    crops, frames, truth = [], [], []
    for path in sorted((args.data / "annotations").glob("*.json")):
        items = json.loads(path.read_bytes())["instances"]
        if not items:
            continue
        image = cv2.imread(str(args.data / "images" / (path.stem + ".jpg")))
        if image is None:
            raise FileNotFoundError(path.stem)
        for item in items:
            if type(item["defected_module"]) is not bool:
                raise ValueError("Expected external boolean module labels")
            pts = [[p["x"], p["y"]] for p in item["corners"]]
            crops.append(preprocess(warp_module(image, pts, "IR"), "IR", None))
            frames.append(path.stem)
            truth.append(item["defected_module"])
    expected = controls["cameras"]["palette"]
    if (len(set(frames)), len(frames), sum(truth)) != (expected["frames"], expected["modules"], expected["positives"]):
        raise ValueError("Different camera dataset or crop order")
    inputs = torch.stack(crops).contiguous(memory_format=torch.channels_last)
    del crops
    scores = []
    print("CPU input", inputs.shape, "threads", args.threads, flush=True)
    with torch.inference_mode():
        for seed in range(3):
            checkpoint = args.raptor / ("seed" + str(seed)) / "IR_all.pt"
            sha = digest(checkpoint)
            if sha != weights["raptor" + str(seed)]:
                raise ValueError("Wrong external expert checkpoint")
            ck = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=True)
            model = make_model("IR", pretrained=False, num_classes=2, backbone=ck["args"]["backbone"])
            model.load_state_dict(ck["state_dict"])
            model = model.to(memory_format=torch.channels_last).eval()
            preds = []
            for batch in inputs.split(16):
                original = model(batch).float().softmax(1)[:, 1]
                flipped = model(batch.flip((3,))).float().softmax(1)[:, 1]
                preds.extend(torch.stack([original, flipped], dim=1).mean(1).tolist())
            scores.append(preds)
            print("Recovered", seed, len(preds), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("xb") as stream:
        np.savez_compressed(stream, frames=np.array(frames), truth=truth, probability=np.mean(scores, axis=0),
                            weights=[weights[f"raptor{i}"] for i in range(3)])
    print("Saved", args.out, digest(args.out), flush=True)


if __name__ == "__main__":
    main()
