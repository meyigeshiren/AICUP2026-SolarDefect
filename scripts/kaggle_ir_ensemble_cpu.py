"""Evaluate fixed IR voting rules using saved polygons on Kaggle CPU."""
import json
from pathlib import Path
import subprocess
import sys

INPUT = Path('/kaggle/input')
OUTPUT = Path('/kaggle/working/ir_ensemble_cpu')


def locate(pattern, parent_name=None):
    paths = [path for path in INPUT.rglob(pattern)
             if parent_name is None or path.parent.name == parent_name]
    if len(paths) != 1:
        raise RuntimeError(f'Expected one {pattern}, found {len(paths)}')
    return paths[0]


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def match_hotspots(geometry, predictions):
    from evaluate import match, to_poly

    target = [to_poly(obj['points']) for obj in geometry]
    votes = {}
    for size, objects in predictions.items():
        hotspots = [to_poly(obj['points']) for obj in objects if obj['label'] == 'hotspot']
        votes[size] = {j for _, j in match(hotspots, target)}
    return votes


RULES = {
    '512_to_960': lambda v: v[512],
    '640_to_960': lambda v: v[640],
    '512_and_640': lambda v: v[512] & v[640],
    'majority': lambda v: (v[512] & v[640]) | (v[512] & v[960]) | (v[640] & v[960]),
    '640_or_512_and_960': lambda v: v[640] | (v[512] & v[960]),
}


def main():
    OUTPUT.mkdir(parents=True)
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'shapely'], check=True)
    sys.path.insert(0, str(locate('diagnose.py', 'source').parent))
    from diagnose import diagnose

    gt = read(locate('validation_gt.json', 'results'))
    data = {size: read(locate(f'predictions_{size}.json', 'ir_geometry')) for size in (512, 640, 960)}
    if any(set(pred) != set(gt) for pred in data.values()):
        raise RuntimeError('Validation frames differ between geometry experiments')
    cases = {name: {} for name in RULES}
    for key in gt:
        geometry = data[960][key]
        votes = match_hotspots(geometry, {size: pred[key] for size, pred in data.items()})
        for name, rule in RULES.items():
            promoted = rule(votes)
            cases[name][key] = [dict(obj, label='hotspot' if j in promoted else 'solar_panel')
                                for j, obj in enumerate(geometry)]
    cases['640_native'] = data[640]
    results = {}
    for name, predictions in cases.items():
        report = diagnose(gt, predictions)
        confusion = report['confusion_gt_to_prediction']
        total = sum(obj['label'] == 'hotspot' for objects in predictions.values() for obj in objects)
        found = confusion['hotspot'].get('hotspot', 0)
        report.update(hotspots_found=found, hotspot_predictions=total, total_false_alarms=total - found)
        results[name] = report
        print(name, report['metrics']['TIoU_hotspot'], found, total - found, flush=True)
    (OUTPUT / 'results.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
    (OUTPUT / 'status.json').write_text(json.dumps({'state': 'complete', 'device': 'CPU',
        'official_score': None, 'scope': 'same IR development groups; no refit'}), encoding='utf-8')


if __name__ == '__main__':
    main()
