"""Make IR hotspot labels consistent across overlapping views of the same module (majority vote).

Test frames are shuffled, but some show the same scene (scripts/multiview_pairs.py finds them and
estimates IR-to-IR homographies). Each base IR polygon of frame a is mapped into frame b; when the mapped
polygon lies inside b's frame, it is matched one-to-one (IoU >= 0.5, greedy) to b's polygons. Matches
are joined into components (one physical module seen in several frames). On training data the
registration matched 99.5% of mapped GT modules and GT hotspot labels agreed in 100% of matches, and on
the four held-out groups a component majority vote raised fused out-of-fold F1 from 0.725 to 0.766.

Only mixed components change. The majority label wins. Ties are broken by the component mean of the
legacy fusion score (IR_all.pt + thermal, frozen calibration) against the calibration threshold, shifted
by --palette-offset on pseudo-colour frames (foreground saturation test). Promoted modules copy the
reason of a hotspot view of the same component; demoted modules lose their reason. Polygons, EO and all
other objects are unchanged.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'src'))
sys.path.insert(0, str(HERE))


def logits(values):
    p = np.clip(values, 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def components(base, pairs):
    from evaluate import match, to_poly
    inside = to_poly([[-5, -5], [645, -5], [645, 517], [-5, 517]])
    parent = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for p in pairs:
        if not p['H']:
            continue
        ka, kb = 'test/IR/image/' + p['a'], 'test/IR/image/' + p['b']
        a, b, H = base[ka], base[kb], np.array(p['H'])
        mapped = [to_poly(cv2.perspectiveTransform(np.float32(o['points']).reshape(-1, 1, 2), H).reshape(-1, 2).tolist())
                  if len(o['points']) > 2 and to_poly(o['points']) is not None else None for o in a]
        keep = [i for i, q in enumerate(mapped) if q is not None and q.within(inside)]
        targets = [j for j, o in enumerate(b) if to_poly(o['points']) is not None]
        for x, y in match([mapped[i] for i in keep], [to_poly(b[j]['points']) for j in targets]):
            parent[find((ka, keep[x]))] = find((kb, targets[y]))
    groups = defaultdict(list)
    for node in list(parent):
        groups[find(node)].append(node)
    return [sorted(g) for g in groups.values() if len(g) > 1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('base', 'pairs', 'inputs', 'test_root', 'out'):
        parser.add_argument('--' + name.replace('_', '-'), type=Path, required=True)
    parser.add_argument('--palette-offset', type=float, default=-0.5)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    base = json.loads(args.base.read_text(encoding='utf-8'))
    comps = components(base, json.loads(args.pairs.read_text()))
    mixed = [c for c in comps if 0 < sum(base[k][i]['label'] == 'hotspot' for k, i in c) < len(c)]
    counts = Counter(components=len(comps), mixed=len(mixed))
    ties = [c for c in mixed if 2 * sum(base[k][i]['label'] == 'hotspot' for k, i in c) == len(c)]
    tie_score = {}
    if ties:
        import joblib
        from infer import ModuleClassifier
        from ir_promote import is_palette
        from thermal import ir_to_gray, module_features
        calibration = json.loads((args.inputs / 'calibration.json').read_text())
        center, scale = np.asarray(calibration['center']), np.asarray(calibration['scale'])
        classifier = ModuleClassifier(args.inputs / 'IR_all.pt', 'IR')
        thermal = joblib.load(args.inputs / 'thermal.joblib')
        needed = defaultdict(set)
        for c in ties:
            for k, i in c:
                needed[k].add(i)
        score, palette = {}, {}
        for key, wanted in needed.items():
            image = cv2.imread(str(args.test_root / key))
            if image is None:
                raise RuntimeError(f'Cannot read {key}')
            palette[key] = is_palette(image)
            valid = [j for j, o in enumerate(base[key]) if len(o['points']) > 2]
            heat = dict(zip(valid, thermal.predict_proba(
                module_features(ir_to_gray(image), [base[key][j]['points'] for j in valid]))[:, 1]))
            wanted = sorted(wanted)
            neural = classifier(image, [base[key][j]['points'] for j in wanted])[:, 1]
            fused = ((logits(np.column_stack((neural, [heat[j] for j in wanted]))) - center) / scale).mean(axis=1)
            for j, s in zip(wanted, fused):
                threshold = calibration['threshold'] + (args.palette_offset if palette[key] else 0.0)
                score[(key, j)] = float(s - threshold)
        for c in ties:
            tie_score[tuple(c)] = float(np.mean([score[n] for n in c]))
    log = []
    for c in mixed:
        hot = [n for n in c if base[n[0]][n[1]]['label'] == 'hotspot']
        decide = 2 * len(hot) > len(c) or (2 * len(hot) == len(c) and tie_score[tuple(c)] >= 0)
        counts['tie'] += 2 * len(hot) == len(c)
        reason = base[hot[0][0]][hot[0][1]]['reason']
        for k, i in c:
            o = base[k][i]
            if decide and o['label'] != 'hotspot':
                base[k][i] = {'label': 'hotspot', 'points': o['points'], 'reason': reason}
                counts['promoted'] += 1
            elif not decide and o['label'] == 'hotspot':
                base[k][i] = {'label': 'solar_panel', 'points': o['points']}
                counts['demoted'] += 1
        log.append({'views': c, 'hot_views': len(hot), 'tie_score': tie_score.get(tuple(c)), 'hotspot': decide})
    with open(args.out, 'x', encoding='utf-8') as stream:
        stream.write(json.dumps(base, ensure_ascii=False, allow_nan=False))
    args.out.with_suffix('.votes.json').write_text(json.dumps(log))
    print(dict(counts), hashlib.sha256(args.out.read_bytes()).hexdigest())


if __name__ == '__main__':
    main()
