"""Mine IR training errors out of group and compare on fixed detector polygons."""
import csv
import json
import math

import cv2
import numpy as np

from evaluate import match, to_poly
from prepare_data import GROUPS, TRAIN
from thermal import ir_to_gray, make_clf, module_features


def mine(train_groups):
    with GROUPS.open(newline='', encoding='utf-8') as stream:
        groups = {row['frame_id']: row['group'] for row in csv.DictReader(stream)}
    features, labels, membership, names = [], [], [], []
    for label in sorted((TRAIN / 'IR/label').glob('*.json')):
        group = groups[label.stem]
        if group not in train_groups:
            continue
        objects = json.loads(label.read_text(encoding='utf-8'))['shapes']
        image = cv2.imread(str(TRAIN / 'IR/image' / f'{label.stem}.jpg'))
        features.append(module_features(ir_to_gray(image), [obj['points'] for obj in objects]))
        labels.extend(obj['label'] == 'hotspot' for obj in objects)
        membership.extend([group] * len(objects))
        names.extend(f'{label.stem}_{index:03d}.jpg' for index in range(len(objects)))
    x, y, g = np.concatenate(features), np.asarray(labels, dtype=bool), np.asarray(membership)
    hard = []
    report = {}
    for group in sorted(set(g)):
        held = np.flatnonzero(g == group)
        scores = make_clf().fit(x[g != group], y[g != group]).predict_proba(x[held])[:, 1]
        defects = np.flatnonzero(y[held])
        normals = np.flatnonzero(~y[held])
        missed = defects[np.argsort(scores[defects])[:math.ceil(len(defects) / 4)]]
        alarms = normals[np.argsort(-scores[normals])[:math.ceil(len(normals) / 10)]]
        hard.extend(names[held[index]] for index in np.concatenate((missed, alarms)))
        report[group] = {'training_groups': sorted(set(g) - {group}),
                         'hard_defects': len(missed), 'hard_normals': len(alarms)}
    return sorted(hard), report, make_clf().fit(x, y)


def at_false_positive_budget(gt, base, probabilities, budget=5):
    """Choose the lowest threshold satisfying the matched-normal alarm budget."""
    normal_scores = []
    for key, objects in gt.items():
        pairs = match([to_poly(obj['points']) for obj in objects],
                      [to_poly(obj['points']) for obj in base[key]])
        normal_scores.extend(probabilities[key][j] for i, j in pairs
                             if objects[i]['label'] == 'solar_panel')
    normal_scores.sort(reverse=True)
    return math.nextafter(normal_scores[budget], math.inf) if len(normal_scores) > budget else 0.0
