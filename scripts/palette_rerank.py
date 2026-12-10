"""Re-rank disputed palette-frame IR modules at a fixed per-frame hotspot count (Codex round 8, v45).

v15 (palette offset 0), v16 (-0.5) and v21 (-0.7) share one IR polygon set. Each v39 IR polygon is
matched one-to-one (IoU >= 0.5, greedy) to that set. Within a frame:
  incumbent   v39 hotspot whose match is a hotspot in v16 but not in v15 (admitted by the -0.5 offset)
  challenger  v39 panel whose match is a hotspot in v21 but not in v16 (admitted only at -0.7)
Every other module, including v39 hotspots already present in v15, is unchanged. In frames with both
kinds, all contested modules are rescored with the legacy fusion (IR_all.pt ConvNeXt with flip TTA plus
thermal logistic regression, frozen calibration) on the actual v39 polygons; the thermal features'
frame-relative part uses every valid polygon of the frame. The top-|incumbents| contested modules
become hotspots, incumbents winning ties. Kept hotspots keep their reasons, promotions get the physics
rule sentence with v22's EO crack flag, demotions become panels without a reason. EO is unchanged.
"""
import argparse
from collections import Counter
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


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('base', 'v15', 'v16', 'v21', 'inputs', 'reason_eo', 'matrix', 'test_root', 'out'):
        parser.add_argument('--' + name.replace('_', '-'), type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    import joblib
    from evaluate import match, to_poly
    from infer import ModuleClassifier
    from rule_reason_candidate import best_sentences, cause
    from thermal import ir_to_gray, module_features
    base, v15, v16, v21 = (read(p) for p in (args.base, args.v15, args.v16, args.v21))
    reason_eo = read(args.reason_eo)
    sentences = best_sentences(read(args.matrix)['matrix'])
    calibration = read(args.inputs / 'calibration.json')
    center, scale = np.asarray(calibration['center']), np.asarray(calibration['scale'])
    classifier = ModuleClassifier(args.inputs / 'IR_all.pt', 'IR')
    if classifier.frame_relative:
        raise ValueError('Legacy classifier must be absolute')
    thermal = joblib.load(args.inputs / 'thermal.joblib')
    counts, log = Counter(), {}
    for key in sorted(k for k in base if '/IR/' in k):
        ref = v16[key]
        if [o['points'] for o in v15[key]] != [o['points'] for o in ref] or \
                [o['points'] for o in v21[key]] != [o['points'] for o in ref]:
            raise ValueError(f'v15/v16/v21 polygons differ in {key}')
        objects = base[key]
        polys = [to_poly(o['points']) for o in objects]
        valid = [p is not None for p in polys]
        mine = [i for i, ok in enumerate(valid) if ok]
        theirs = [j for j, o in enumerate(ref) if to_poly(o['points']) is not None]
        pairs = match([to_poly(ref[j]['points']) for j in theirs], [polys[i] for i in mine])
        ref_of = {mine[b]: theirs[a] for a, b in pairs}
        incumbents, challengers = [], []
        for i, o in enumerate(objects):
            j = ref_of.get(i)
            if j is None or not valid[i]:
                continue
            hot = [s[key][j]['label'] == 'hotspot' for s in (v15, v16, v21)]
            if o['label'] == 'hotspot' and hot[1] and not hot[0]:
                incumbents.append(i)
            elif o['label'] != 'hotspot' and hot[2] and not hot[1]:
                challengers.append(i)
        counts['incumbents'] += len(incumbents)
        counts['challengers'] += len(challengers)
        if not incumbents or not challengers:
            continue
        counts['contested_frames'] += 1
        image = cv2.imread(str(args.test_root / key))
        if image is None:
            raise RuntimeError(f'Cannot read {key}')
        index = [i for i in range(len(objects)) if valid[i]]
        points = [objects[i]['points'] for i in index]
        heat_all = thermal.predict_proba(module_features(ir_to_gray(image), points))[:, 1]
        heat = dict(zip(index, heat_all))
        contested = incumbents + challengers
        neural = np.concatenate([classifier(image, [objects[i]['points'] for i in contested[j:j + 16]])[:, 1]
                                 for j in range(0, len(contested), 16)])
        score = ((logits(np.column_stack((neural, [heat[i] for i in contested]))) - center) / scale).mean(axis=1)
        order = sorted(range(len(contested)), key=lambda n: (-score[n], n >= len(incumbents)))
        winners = {contested[n] for n in order[:len(incumbents)]}
        promote = [i for i in challengers if i in winners]
        demote = [i for i in incumbents if i not in winners]
        log[key] = {'incumbents': {str(i): float(score[n]) for n, i in enumerate(incumbents)},
                    'challengers': {str(i): float(score[len(incumbents) + n]) for n, i in enumerate(challengers)},
                    'promoted': promote, 'demoted': demote}
        if not promote:
            continue
        counts['changed_frames'] += 1
        counts['exchanges'] += len(promote)
        eo = any(o['label'] == 'crack' for o in reason_eo.get(key.replace('/IR/', '/EO/'), []))
        features = module_features(ir_to_gray(image), [objects[i]['points'] for i in promote])
        for i, f in zip(promote, features):
            objects[i] = {'label': 'hotspot', 'points': objects[i]['points'], 'reason': sentences[cause(f[2], f[3], f[4], eo)]}
        for i in demote:
            objects[i] = {'label': 'solar_panel', 'points': objects[i]['points']}
    with open(args.out, 'x', encoding='utf-8') as stream:
        stream.write(json.dumps(base, ensure_ascii=False, allow_nan=False))
    args.out.with_suffix('.scores.json').write_text(json.dumps(log))
    print(dict(counts), hashlib.sha256(args.out.read_bytes()).hexdigest())


if __name__ == '__main__':
    main()
