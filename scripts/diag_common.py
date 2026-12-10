"""Shared helpers for the Phase 1 v70 error audit (diagnostics only, no training).

Per-object decomposition of the official TIoU (evaluation kit README section 5) reusing
`src/evaluate.py` so the numbers agree with the local scorer, plus loaders for the official
training labels and the frame -> site (group) table.
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from evaluate import iou, match, to_poly  # noqa: E402
from shapely.ops import unary_union  # noqa: E402

TRAIN = ROOT / 'data' / '9_16_train_set' / 'train'
GROUPS_CSV = ROOT / 'data' / 'supplement' / 'SolarDefectDataset_supplement' / 'train_groups.csv'


def frame_id(key):
    """'test/IR/image/train_0003.jpg' -> 'train_0003'."""
    return key.rsplit('/', 1)[-1].rsplit('.', 1)[0]


def load_groups(path=GROUPS_CSV):
    with open(path, encoding='utf-8') as stream:
        return {r['frame_id']: r['group'] for r in csv.DictReader(stream)}


def load_train_gt(mod, frames=None, root=TRAIN):
    """Official training labels as {key: [objects]}, keyed like the fold prediction files."""
    out = {}
    for path in sorted((root / mod / 'label').glob('*.json')):
        fid = path.stem
        if frames is not None and fid not in frames:
            continue
        shapes = json.loads(path.read_text(encoding='utf-8'))['shapes']
        out[f'test/{mod}/image/{fid}.jpg'] = [
            {'label': s['label'], 'points': s['points'], 'reason': s.get('reason')} for s in shapes]
    return out


def tiou_objects(gts, preds):
    """Per-object TIoU terms for one image and one class.

    Returns (r, s) where r[i] is r(g_i) and s[j] is s(p_j) after the duplicate rule, exactly as
    `evaluate.tiou_image` sums them (README section 5 steps 1-3).
    """
    r = [0.0] * len(gts)
    for i, g in enumerate(gts):
        best, best_inter = None, 0.0
        for p in preds:
            if g is None or p is None:
                continue
            inter = g.intersection(p).area
            if inter > best_inter:
                best, best_inter = p, inter
        if best is not None:
            r[i] = iou(g, best)[0] * best_inter / g.area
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
    keep = {}
    for i, t in enumerate(targets):
        if t is None:
            continue
        if t not in keep or scores[i] > scores[keep[t]]:
            keep[t] = i
    kept = set(keep.values())
    s = [scores[i] if i in kept else 0.0 for i in range(len(preds))]
    return r, s


class ClassStats:
    """Accumulates per-class error terms over images (counts, TP/FN/FP, IoU, r, s)."""

    def __init__(self):
        self.n_gt = self.n_pred = self.tp = 0
        self.r_sum = self.s_sum = 0.0
        self.tp_iou, self.tp_r, self.tp_s = [], [], []
        self.cause_gt, self.cause_tp = defaultdict(int), defaultdict(int)

    def add(self, g_objs, p_objs, cause_of=None):
        gs = [to_poly(o['points']) for o in g_objs]
        ps = [to_poly(o['points']) for o in p_objs]
        self.n_gt += len(gs)
        self.n_pred += len(ps)
        r, s = tiou_objects(gs, ps) if gs and ps else ([0.0] * len(gs), [0.0] * len(ps))
        self.r_sum += sum(r)
        self.s_sum += sum(s)
        pairs = match(gs, ps)
        self.tp += len(pairs)
        for gi, pi in pairs:
            self.tp_iou.append(iou(gs[gi], ps[pi])[0])
            self.tp_r.append(r[gi])
            self.tp_s.append(s[pi])
        if cause_of is not None:
            hit = {gi for gi, _ in pairs}
            for gi, o in enumerate(g_objs):
                c = cause_of(o)
                self.cause_gt[c] += 1
                self.cause_tp[c] += int(gi in hit)

    def merge(self, other):
        self.n_gt += other.n_gt
        self.n_pred += other.n_pred
        self.tp += other.tp
        self.r_sum += other.r_sum
        self.s_sum += other.s_sum
        self.tp_iou += other.tp_iou
        self.tp_r += other.tp_r
        self.tp_s += other.tp_s
        for k, v in other.cause_gt.items():
            self.cause_gt[k] += v
        for k, v in other.cause_tp.items():
            self.cause_tp[k] += v

    def row(self):
        mean = lambda v: sum(v) / len(v) if v else None
        rc = self.r_sum / self.n_gt if self.n_gt else 0.0
        pc = self.s_sum / self.n_pred if self.n_pred else 0.0
        fn, fp = self.n_gt - self.tp, self.n_pred - self.tp
        return {
            'gt': self.n_gt, 'pred': self.n_pred, 'tp': self.tp,
            'fn': fn, 'fn_rate': fn / self.n_gt if self.n_gt else None,
            'fp': fp, 'fp_rate': fp / self.n_pred if self.n_pred else None,
            'tp_mean_iou': mean(self.tp_iou), 'tp_mean_r': mean(self.tp_r), 'tp_mean_s': mean(self.tp_s),
            'R': rc, 'P': pc, 'F1_TIoU': 2 * rc * pc / (rc + pc) if rc + pc > 0 else 0.0,
            'cause_recall': {k: [self.cause_tp[k], self.cause_gt[k]] for k in sorted(self.cause_gt)},
        }


def per_group_stats(gt, pred, groups, classes, cause_of=None):
    """{class: {group or 'ALL': row}} over the keys of `gt` (images absent in `pred` count as empty)."""
    acc = {c: defaultdict(ClassStats) for c in classes}
    for key, g_objs in gt.items():
        grp = groups[frame_id(key)]
        p_objs = pred.get(key, [])
        for c in classes:
            acc[c][grp].add([o for o in g_objs if o['label'] == c], [o for o in p_objs if o['label'] == c],
                            cause_of if c != 'solar_panel' else None)
    out = {}
    for c in classes:
        total = ClassStats()
        for st in acc[c].values():
            total.merge(st)
        out[c] = {g: acc[c][g].row() for g in sorted(acc[c])}
        out[c]['ALL'] = total.row()
    return out


def fmt(v, nd=3):
    if v is None:
        return '–'
    if isinstance(v, float):
        return f'{v:.{nd}f}'
    return str(v)


def markdown_table(stats, title):
    """Render per_group_stats output for one class as a markdown table."""
    head = ('| 案場 | GT | 預測 | TP | FN（比例） | FP（比例） | TP 平均 IoU | TP 平均 r(g) | TP 平均 s(p) '
            '| R | P | F1-TIoU |')
    lines = [f'**{title}**', '', head, '|' + ' --- |' * 12]
    for g, r in stats.items():
        lines.append(f"| {g} | {r['gt']} | {r['pred']} | {r['tp']} | {r['fn']} ({fmt(r['fn_rate'], 2)}) | "
                     f"{r['fp']} ({fmt(r['fp_rate'], 2)}) | {fmt(r['tp_mean_iou'])} | {fmt(r['tp_mean_r'])} | "
                     f"{fmt(r['tp_mean_s'])} | {fmt(r['R'])} | {fmt(r['P'])} | {fmt(r['F1_TIoU'])} |")
    return '\n'.join(lines)
