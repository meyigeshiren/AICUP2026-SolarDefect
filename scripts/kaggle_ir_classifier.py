"""Train a binary IR module classifier and evaluate on held-out detector polygons."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import traceback

ROOT = Path('/kaggle/working/solar')
OUTPUT = Path('/kaggle/working/classifier_results')


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    status = {'state': 'starting', 'official_score': None}
    status_path = OUTPUT / 'status.json'
    try:
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError('Kaggle GPU required')
        status['gpu'] = torch.cuda.get_device_name(0)
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q',
                        'timm==1.0.30', 'ultralytics==8.4.198', 'shapely', 'scikit-learn'], check=True)
        os.environ['WANDB_MODE'] = 'disabled'
        os.environ['YOLO_CONFIG_DIR'] = '/kaggle/working/yolo_config'
        manifests = list(Path('/kaggle/input').rglob('input_manifest.json'))
        # Select the training dataset containing this runner's supporting source.
        sources = [p.parent for p in manifests if (p.parent / 'scripts/kaggle_ir_trial.py').is_file()]
        if len(sources) != 1:
            raise RuntimeError(f'Expected one classifier training dataset, found {len(sources)}')
        sys.path.insert(0, str(sources[0] / 'scripts'))
        from kaggle_ir_trial import stage_inputs, save_json
        stage_inputs(sources[0], ROOT)
        sys.path.insert(0, str(ROOT / 'src'))
        shutil.copytree(ROOT / 'src', OUTPUT / 'source', dirs_exist_ok=True)
        shutil.copy2(ROOT / 'input_manifest.json', OUTPUT / 'input_manifest.json')
        predictions = list(Path('/kaggle/input').rglob('validation_raw.json'))
        if len(predictions) != 1:
            raise RuntimeError('Expected one completed detector validation output')
        base_dir = predictions[0].parent
        gt = json.loads((base_dir / 'validation_gt.json').read_text())
        base = json.loads(predictions[0].read_text())
        split = json.loads((base_dir / 'split_manifest.json').read_text())
        if set(base) != set(gt) or split['all_training']:
            raise RuntimeError('Invalid detector validation provenance')
        import cv2
        from diagnose import diagnose
        from evaluate import evaluate
        from infer import ModuleClassifier

        use_hard_examples = (ROOT / 'src/ir_hard_examples.py').is_file()
        trials = [(str(weight), weight) for weight in (1.0, 2.0, 4.0)]
        if use_hard_examples:
            import joblib
            from ir_hard_examples import at_false_positive_budget, mine
            from thermal import ir_to_gray, module_features

            status.update(state='mining')
            save_json(status_path, status)
            hard, mining_report, thermal_model = mine(split['train_groups'])
            hard_path = OUTPUT / 'hard_examples.json'
            save_json(hard_path, hard)
            save_json(OUTPUT / 'mining_report.json', mining_report)
            joblib.dump(thermal_model, OUTPUT / 'thermal.joblib')
            trials = [('thermal', 1.0), ('control', 1.0), ('hard_examples', 1.0)]
        comparisons = {}
        for name, anomaly_weight in trials:
            trial_output = OUTPUT / (name if use_hard_examples else f'weight_{anomaly_weight:g}')
            trial_output.mkdir(parents=True, exist_ok=True)
            if name != 'thermal':
                status.update(state='training', trial=name, epochs=12, anomaly_weight=anomaly_weight)
                save_json(status_path, status)
                command = [sys.executable, '-u', str(ROOT / 'src/train_cls.py'),
                           '--mod', 'IR', '--binary', '--balance-causes', '--anomaly-weight', str(anomaly_weight),
                           '--device', 'cuda', '--epochs', '12', '--batch', '32', '--workers', '2',
                           '--normals-per-epoch', '2000', '--val-groups', ','.join(split['val_groups']),
                           '--min-resolution', '0.5', '--out', str(trial_output / 'training')]
                if name == 'hard_examples':
                    command += ['--hard-examples', str(hard_path)]
                subprocess.run(command, check=True)
                model_path = trial_output / 'training/IR.pt'
                checkpoint = torch.load(model_path, map_location='cpu')
                if set(checkpoint['train_groups']) != set(split['train_groups']):
                    raise RuntimeError('Classifier training group mismatch')
                clf = ModuleClassifier(model_path, 'IR')
            status.update(state='validating', trial=name)
            save_json(status_path, status)
            probabilities = {}
            for index, (key, objects) in enumerate(base.items()):
                path = ROOT / 'data/9_16_train_set/train/IR/image' / Path(key).name
                image = cv2.imread(str(path))
                if image is None:
                    raise FileNotFoundError(path)
                if name == 'thermal':
                    polygons = [obj['points'] for obj in objects]
                    probabilities[key] = (thermal_model.predict_proba(
                        module_features(ir_to_gray(image), polygons))[:, 1].tolist() if polygons else [])
                    continue
                scores = []
                # Bound crop inference memory on scenes containing many modules.
                for start in range(0, len(objects), 16):
                    chunk = objects[start:start + 16]
                    scores.extend(float(1 - p[0]) for p in clf(image, [o['points'] for o in chunk]))
                probabilities[key] = scores
                if index % 50 == 0:
                    print(f'Validated {index}/{len(base)} images', flush=True)
            save_json(trial_output / 'probabilities.json', probabilities)
            if name != 'thermal':
                del clf
                torch.cuda.empty_cache()
            reports = []
            thresholds = [0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.975, 0.99]
            budget_threshold = None
            if use_hard_examples:
                budget_threshold = at_false_positive_budget(gt, base, probabilities)
                thresholds.append(budget_threshold)
            for threshold in thresholds:
                pred = {key: [{**obj, 'label': 'hotspot' if score >= threshold else 'solar_panel',
                              'score': score} for obj, score in zip(objects, probabilities[key])]
                        for key, objects in base.items()}
                metrics = evaluate(gt, pred, text=False)
                metrics.pop('score')
                metrics.pop('F1_TEXT')
                diagnostic = diagnose(gt, pred)
                report = {'threshold': threshold, 'metrics': metrics}
                if use_hard_examples:
                    confusion = diagnostic['confusion_gt_to_prediction']
                    report.update(at_budget_threshold=threshold == budget_threshold,
                                  hotspots_found=confusion['hotspot'].get('hotspot', 0),
                                  matched_normal_alarms=confusion['solar_panel'].get('hotspot', 0),
                                  total_hotspot_predictions=sum(obj['label'] == 'hotspot'
                                      for objects in pred.values() for obj in objects),
                                  causes=diagnostic['inferred_cause_coverage'])
                reports.append(report)
                save_json(trial_output / f'diagnostics_{threshold}.json', diagnostic)
            save_json(trial_output / 'threshold_metrics.json', reports)
            save_json(trial_output / 'split_manifest.json', split)
            with (trial_output / 'environment.txt').open('w') as stream:
                subprocess.run([sys.executable, '-m', 'pip', 'freeze'], stdout=stream, check=True)
            comparisons[name] = reports
            save_json(OUTPUT / 'comparisons.json', comparisons)
        status.update(state='complete', results=comparisons,
                      validation_scope='IR only, threshold selection on development holdout')
        save_json(status_path, status)
    except BaseException:
        status.update(state='failed', error=traceback.format_exc())
        status_path.write_text(json.dumps(status, indent=2))
        raise


if __name__ == '__main__':
    main()
