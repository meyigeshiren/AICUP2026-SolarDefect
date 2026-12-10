"""Stage allowlisted training inputs and private Kaggle kernel metadata."""
import hashlib
import argparse
import json
from pathlib import Path
import shutil
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--classifier', action='store_true')
    mode.add_argument('--hard-examples', action='store_true')
    mode.add_argument('--eo-geometry', action='store_true')
    args = parser.parse_args()
    classifier = args.classifier or args.hard_examples
    staging = ROOT / ('work/kaggle_ir_hard_v1' if args.hard_examples else
                      'work/kaggle_ir_classifier_v2' if classifier else
                      'work/kaggle_eo_geometry_v1' if args.eo_geometry else 'work/kaggle_ir_v1')
    dataset = staging / 'dataset'
    kernel = staging / 'kernel'
    dataset.mkdir(parents=True, exist_ok=True)
    kernel.mkdir(parents=True, exist_ok=True)
    source_names = ['prepare_data.py', 'crops.py', 'irnorm.py', 'infer.py', 'rootcause.py',
                    'evaluate.py', 'diagnose.py']
    files = [ROOT / 'src' / name for name in source_names]
    if classifier:
        files += [ROOT / 'src' / name for name in ['train_cls.py', 'resolution.py']]
        files += [ROOT / 'scripts/kaggle_ir_trial.py']
    if args.hard_examples:
        files += [ROOT / 'src' / name for name in ['thermal.py', 'ir_hard_examples.py']]
    if args.eo_geometry:
        files += [ROOT / 'scripts/kaggle_ir_trial.py']
    training_data = ROOT / 'data/9_16_train_set/train' / ('EO' if args.eo_geometry else 'IR')
    files += sorted(training_data.rglob('*.jpg'))
    files += sorted(training_data.rglob('*.json'))
    files += [ROOT / 'data/supplement/SolarDefectDataset_supplement/train_groups.csv']
    if not any(p.suffix == '.jpg' for p in files):
        raise RuntimeError('Training images missing')
    manifest = {}
    with zipfile.ZipFile(dataset / 'solar_training.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
        for path in files:
            relative = path.relative_to(ROOT).as_posix()
            manifest[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
            archive.write(path, relative)
        archive.writestr('input_manifest.json', json.dumps(manifest, indent=2))
    with zipfile.ZipFile(dataset / 'solar_training.zip') as archive:
        if archive.testzip() is not None:
            raise RuntimeError('Invalid training archive')
    dataset_slug = ('solar-ir-hard-inputs-v1' if args.hard_examples else
                    'solar-ir-classifier-inputs-v2' if classifier else
                    'solar-eo-geometry-inputs-v1' if args.eo_geometry else 'solar-ir-training-v1')
    metadata = {'id': f'sbbooo/{dataset_slug}', 'title': dataset_slug.replace('-', ' '),
                'licenses': [{'name': 'other'}],
                'description': 'Private AI CUP training inputs for authorized team use. Original competition terms apply.'}
    (dataset / 'dataset-metadata.json').write_text(json.dumps(metadata, indent=2))
    runner = ('kaggle_ir_classifier.py' if classifier else
              'kaggle_eo_geometry.py' if args.eo_geometry else 'kaggle_ir_trial.py')
    shutil.copy2(ROOT / 'scripts' / runner, kernel / 'main.py')
    kernel_slug = ('solar-ir-hard-examples-v1' if args.hard_examples else
                   'solar-ir-penalty-comparison-v1' if classifier else
                   'solar-eo-geometry-v1' if args.eo_geometry else 'solar-ir-segmentation-v1')
    metadata = {'id': f'sbbooo/{kernel_slug}', 'title': kernel_slug.replace('-', ' '),
                'code_file': 'main.py', 'language': 'python', 'kernel_type': 'script',
                'is_private': True, 'enable_gpu': True, 'enable_internet': True,
                'dataset_sources': [f'sbbooo/{dataset_slug}'],
                'competition_sources': [],
                'kernel_sources': ['sbbooo/solar-ir-segmentation-v1'] if classifier else [],
                'model_sources': []}
    (kernel / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2))
    print(json.dumps({'files': len(files), 'archive_bytes': (dataset / 'solar_training.zip').stat().st_size,
                      'staging': str(staging)}))


if __name__ == '__main__':
    main()
