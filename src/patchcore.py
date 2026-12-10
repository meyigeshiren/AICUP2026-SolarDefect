"""Few-shot anomaly scoring of module crops (PatchCore-style, no anomaly labels needed).

A memory bank of DINOv2 patch features is built from *normal* module crops only. A
module's anomaly score is the distance of its most unusual patches to that bank, then
normalised against the other modules in the same frame (most modules in a frame are
normal, so this cancels scene-level lighting / soiling / palette differences).

    python src/patchcore.py --mod IR            # bank from non-val groups, report val AUC/AP
    python src/patchcore.py --mod IR --all      # bank from every training frame
"""
import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import timm
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score

from irnorm import ir_to_gray
from prepare_data import VAL_GROUPS
from train_cls import extract

ROOT = Path(__file__).resolve().parents[1]
SIZE = {"EO": (224, 336), "IR": (168, 252)}  # (w, h), multiples of 14
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


class PatchCore:
    def __init__(self, mod, device=None):
        self.mod = mod
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=True,
                                       num_classes=0, dynamic_img_size=True).to(self.device).eval()
        self.bank = None

    def _prep(self, img):
        if self.mod == "IR":
            img = ir_to_gray(img)
        img = cv2.resize(img, SIZE[self.mod], interpolation=cv2.INTER_AREA)
        x = (img[:, :, ::-1].astype(np.float32) / 255 - MEAN) / STD
        return torch.from_numpy(x.transpose(2, 0, 1).copy())

    @torch.no_grad()
    def features(self, imgs, bs=64):
        """List of crops -> (N, P, D) L2-normalised patch tokens."""
        out = []
        for i in range(0, len(imgs), bs):
            x = torch.stack([self._prep(im) for im in imgs[i:i + bs]]).to(self.device)
            with torch.autocast(self.device.type, enabled=self.device.type == "cuda"):
                tok = self.model.forward_features(x)[:, self.model.num_prefix_tokens:]
            out.append(F.normalize(tok.float(), dim=-1))
        return torch.cat(out)

    def fit(self, imgs, keep=60000):
        feats = self.features(imgs).flatten(0, 1)
        idx = torch.randperm(len(feats), device=feats.device)[:keep]
        self.bank = feats[idx].half()

    @torch.no_grad()
    def score(self, imgs, topk=5):
        """Mean of the top-k patch NN distances per crop."""
        if not imgs:
            return np.zeros(0)
        res = []
        for f in self.features(imgs):
            d = torch.cdist(f.half()[None], self.bank[None])[0].min(dim=1).values.float()
            res.append(d.topk(min(topk, len(d))).values.mean().item())
        return np.array(res)

    def save(self, path):
        torch.save({"bank": self.bank.cpu(), "mod": self.mod}, path)

    def load(self, path):
        self.bank = torch.load(path, map_location="cpu")["bank"].to(self.device)
        return self


def frame_normalise(scores, frames):
    """Robust z-score of each module against the other modules in its frame."""
    out = np.zeros_like(scores)
    by = defaultdict(list)
    for i, f in enumerate(frames):
        by[f].append(i)
    for idx in by.values():
        s = scores[idx]
        med = np.median(s)
        mad = np.median(np.abs(s - med)) * 1.4826 + 1e-3
        out[idx] = (s - med) / mad if len(idx) >= 4 else (s - med) / 0.05
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mod", choices=["EO", "IR"], required=True)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--n-normal", type=int, default=3000, help="normal crops in the bank")
    ap.add_argument("--out", default=str(ROOT / "work" / "patchcore"))
    a = ap.parse_args()
    random.seed(0)
    torch.manual_seed(0)
    rows = extract(a.mod, ROOT / "work" / "crops" / a.mod)
    pool = [r for r in rows if a.all or r["group"] not in VAL_GROUPS]
    normals = [r for r in pool if int(r["cls"]) == 0]
    # sample normals evenly over groups so one long sequence does not dominate the bank
    by_g = defaultdict(list)
    for r in normals:
        by_g[r["group"]].append(r)
    per = max(1, a.n_normal // len(by_g))
    bank_rows = [r for g in by_g.values() for r in random.sample(g, min(per, len(g)))]
    pc = PatchCore(a.mod)
    pc.fit([cv2.imread(r["path"]) for r in bank_rows])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pc.save(out / f"{a.mod}{'_all' if a.all else ''}.pt")
    print("bank", tuple(pc.bank.shape), "from", len(bank_rows), "crops")
    if a.all:
        return
    val = [r for r in rows if r["group"] in VAL_GROUPS]
    s = pc.score([cv2.imread(r["path"]) for r in val])
    z = frame_normalise(s, [r["fid"] for r in val])
    y = np.array([int(r["cls"]) > 0 for r in val])
    for name, v in [("raw", s), ("frame-z", z)]:
        msg = f"{name}: AUC {roc_auc_score(y, v):.4f} AP {average_precision_score(y, v):.4f}"
        for q in (0.99, 0.995, 0.998):
            t = np.quantile(v, q)
            pr = v >= t
            msg += f" | top{(1 - q) * 100:.1f}%: P {(pr & y).sum() / pr.sum():.2f} R {(pr & y).sum() / y.sum():.2f}"
        print(msg)
    groups = np.array([r["group"] for r in val])
    for g in sorted(set(groups[y])):
        m = groups == g
        print(g, "AUC frame-z", round(roc_auc_score(y[m], z[m]), 4), "n_anom", int(y[m].sum()))


if __name__ == "__main__":
    main()
