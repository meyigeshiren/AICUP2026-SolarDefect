"""Root-cause text generation.

The training reasons form a small set of root-cause categories, each written as many
paraphrases (the official scorer compares against per-category reference sets). We
  1. assign every training reason to a category (keyword rules, verified by co-occurrence),
  2. pick for each category the in-pool sentence with the best leave-one-out BERTScore
     against the rest of that category,
  3. at inference, choose the sentence that maximises the expected score under the
     predicted category posterior (score matrix: candidate x category).
"""
import glob
import json
import os
import re
import csv
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "data" / "9_16_train_set" / "train"
CATEGORIES = ["H_board", "H_hidden", "H_bypass", "H_cellcrack", "C_struct", "C_surface", "C_impact"]


def categorize(label, reason):
    r = reason
    if label == "hotspot":
        if "旁路" in r or ("電池串" in r and "破裂" not in r):
            return "H_bypass"
        if ("電池片" in r and "裂紋" in r) or "單片" in r:
            return "H_cellcrack"
        if re.search("隱裂|微裂|電性|接觸", r) and "模組板" not in r:
            return "H_hidden"
        return "H_board"
    if re.search("衝擊|外力", r):
        return "C_impact"
    if re.search("導電|電流|電性|電路", r):
        return "C_struct"
    return "C_surface"


def load_pool(exclude_groups=()):
    pool = defaultdict(list)
    from prepare_data import GROUPS
    groups = {r["frame_id"]: r["group"] for r in csv.DictReader(open(GROUPS))}
    for mod in ["EO", "IR"]:
        for f in sorted(glob.glob(str(TRAIN / mod / "label" / "*.json"))):
            if groups[Path(f).stem] in exclude_groups:
                continue
            for s in json.load(open(f, encoding="utf-8"))["shapes"]:
                if s["label"] != "solar_panel" and s.get("reason"):
                    pool[categorize(s["label"], s["reason"])].append(s["reason"])
    return pool


def build_matrix(out_path, exclude_groups=()):
    """Score every distinct candidate sentence against every category (leave-one-out max)."""
    from bert_score import BERTScorer
    scorer = BERTScorer(model_type="bert-base-chinese", num_layers=8, lang="zh", rescale_with_baseline=True)
    pool = load_pool(exclude_groups)
    refs = {k: sorted(set(v)) for k, v in pool.items()}
    cands = sorted({s for v in refs.values() for s in v})
    matrix = {}
    for c in cands:
        row = {}
        for k in CATEGORIES:
            rk = [r for r in refs.get(k, []) if r != c]
            if not rk:
                row[k] = 0.0
                continue
            _, _, F = scorer.score([c], [rk])
            row[k] = F.item()
        matrix[c] = row
    json.dump({"refs": refs, "counts": {k: len(v) for k, v in pool.items()}, "matrix": matrix,
               "excluded_groups": sorted(exclude_groups), "categories_are_inferred": True},
              open(out_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return matrix


class ReasonPicker:
    def __init__(self, path=ROOT / "work" / "reason_matrix.json"):
        d = json.load(open(path, encoding="utf-8"))
        self.matrix = d["matrix"]
        self.refs = d["refs"]
        self.counts = d.get("counts", {})
        self.cands = list(self.matrix)

    def label_prior(self, label):
        """Training-only fallback when no instance classifier posterior exists."""
        prefix = {"hotspot": "H_", "crack": "C_"}[label]
        values = {k: float(self.counts.get(k, len(self.refs.get(k, []))))
                  for k in CATEGORIES if k.startswith(prefix) and self.refs.get(k)}
        total = sum(values.values())
        if not total:
            raise ValueError(f"No reference categories for {label}")
        return {k: v / total for k, v in values.items()}

    def pick(self, posterior, label=None):
        """posterior: {category: prob}. Candidates are restricted to the label's family."""
        prefix = {"hotspot": "H_", "crack": "C_"}.get(label, "")
        best, best_v = None, -1e9
        for c in self.cands:
            if prefix and not any(c in self.refs.get(k, []) for k in CATEGORIES if k.startswith(prefix)):
                continue
            v = sum(p * self.matrix[c][k] for k, p in posterior.items())
            if v > best_v:
                best, best_v = c, v
        return best, best_v


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "work" / "reason_matrix.json")
    ap.add_argument("--exclude-groups", default="", help="comma-separated holdout groups; exclude from candidates AND refs")
    a = ap.parse_args()
    out = a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    m = build_matrix(out, set(filter(None, a.exclude_groups.split(","))))
    for k in CATEGORIES:
        best = max(m, key=lambda c: m[c][k])
        print(k, round(m[best][k], 3), best)
