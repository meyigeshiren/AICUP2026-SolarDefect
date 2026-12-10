"""Compare saved thermal and ConvNeXt scores with group-separated calibration."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from diagnose import diagnose
from evaluate import match, to_poly
from prepare_data import GROUPS


def calibrate(scores, normals, rate):
    """Express each score relative to the model's high-scoring normal tail."""
    logits = np.log(np.clip(scores, 1e-7, 1 - 1e-7) / np.clip(1 - scores, 1e-7, 1))
    low, high = np.quantile(logits[normals], [1 - 10 * rate, 1 - rate], axis=0)
    return (logits - high) / np.maximum(high - low, 1e-6)


def cutoff(scores, normals, budget):
    normal_scores = np.sort(scores[normals])
    if budget >= len(normal_scores):
        return 0.0 if not len(scores) else float(np.min(scores))
    return float(np.nextafter(normal_scores[-budget - 1], np.inf))


def candidates(calibrated, detector_scores, confidence_floors):
    mean = calibrated.mean(axis=1)
    results = dict(control=calibrated[:, 0], thermal=calibrated[:, 1],
                   mean=mean, maximum=calibrated.max(axis=1))
    for floor in confidence_floors:
        results[f'mean_detector_{floor:g}'] = np.where(detector_scores >= floor, mean, -np.inf)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--geometry', type=Path, required=True)
    parser.add_argument('--scores', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--total-alarm-budget', type=int,
                        help='Count both matched normal and unmatched hotspot predictions')
    parser.add_argument('--detector-confidence-floor', type=float, action='append', default=[],
                        help='Also test mean fusion with hotspot calls limited to boxes above this confidence')
    args = parser.parse_args()
    if args.total_alarm_budget is not None and args.total_alarm_budget < 1:
        parser.error('--total-alarm-budget must be positive')
    if any(not 0 <= floor <= 1 for floor in args.detector_confidence_floor):
        parser.error('--detector-confidence-floor must be between 0 and 1')
    gt = json.loads((args.geometry / 'validation_gt.json').read_text())
    base = json.loads((args.geometry / 'validation_raw.json').read_text())
    models = [json.loads((args.scores / name / 'probabilities.json').read_text())
              for name in ('control', 'thermal')]
    if any(set(data) != set(gt) for data in [base, *models]):
        raise ValueError('Geometry and score frame keys differ')
    with GROUPS.open(newline='', encoding='utf-8') as stream:
        groups = {row['frame_id']: row['group'] for row in csv.DictReader(stream)}
    keys, labels, membership, scores = [], [], [], []
    for key, preds in base.items():
        objects = gt[key]
        pairs = match([to_poly(o['points']) for o in objects],
                      [to_poly(o['points']) for o in preds])
        matched = {j: objects[i]['label'] for i, j in pairs}
        if any(len(model[key]) != len(preds) for model in models):
            raise ValueError(f'Geometry and scores differ in length for {key}')
        for j in range(len(preds)):
            keys.append((key, j))
            labels.append(matched.get(j, 'unmatched'))
            membership.append(groups[Path(key).stem])
            scores.append([model[key][j] for model in models])
    labels, membership, scores = map(np.asarray, (labels, membership, scores))
    detector_scores = (np.asarray([base[key][index]['score'] for key, index in keys])
                       if args.detector_confidence_floor else np.empty(0))
    if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError('Scores must be finite probabilities')
    normals = labels == 'solar_panel'
    alarm_reference = normals if args.total_alarm_budget is None else labels != 'hotspot'
    pooled_budget = args.total_alarm_budget if args.total_alarm_budget is not None else 5
    rate = pooled_budget / alarm_reference.sum()
    if rate >= 0.1:
        parser.error('Alarm budget must be less than 10% of the reference negatives')
    def trial_scores(calibration_normals):
        return candidates(calibrate(scores, calibration_normals, rate),
                          detector_scores, args.detector_confidence_floor)

    pooled = {name: np.isfinite(values) & (values >= cutoff(values, alarm_reference, pooled_budget))
              for name, values in trial_scores(normals).items()}
    held_out = {name: np.zeros(len(keys), dtype=bool) for name in pooled}
    budgets = {}
    for group in sorted(set(membership)):
        held = membership == group
        calibration_normals = normals & ~held
        calibration_negatives = alarm_reference & ~held
        budget = pooled_budget * int(calibration_negatives.sum()) // int(alarm_reference.sum())
        budgets[group] = budget
        for name, values in trial_scores(calibration_normals).items():
            selected = values[held]
            held_out[name][held] = np.isfinite(selected) & (selected >= cutoff(values, calibration_negatives, budget))

    report = {'target_alarm_rate': rate, 'pooled_budget': pooled_budget,
              'alarm_definition': 'matched_normal' if args.total_alarm_budget is None else 'matched_normal_or_unmatched',
              'group_calibration_budgets': budgets}
    for protocol, decisions in [('pooled_exploratory', pooled), ('leave_one_group_out', held_out)]:
        report[protocol] = {}
        for name, chosen in decisions.items():
            pred = {key: [dict(obj, label='solar_panel') for obj in objects]
                    for key, objects in base.items()}
            for index in np.flatnonzero(chosen):
                key, j = keys[index]
                pred[key][j]['label'] = 'hotspot'
            diagnostic = diagnose(gt, pred)
            report[protocol][name] = {
                'counts': dict(Counter(labels[chosen])),
                'total_false_alarms': int(np.count_nonzero(chosen & (labels != 'hotspot'))),
                'by_group': {g: dict(Counter(labels[chosen & (membership == g)]))
                             for g in sorted(set(membership))},
                'hotspot_tiou': diagnostic['metrics']['TIoU_hotspot'],
                'normal_tiou': diagnostic['metrics']['TIoU_solar_panel'],
                'causes': diagnostic['inferred_cause_coverage'],
            }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
