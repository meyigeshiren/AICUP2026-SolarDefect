"""Prepare a private lab source bundle and SHA-256 inventory; CPU file IO only."""
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
ARCHIVES = ['9_16_train_set.zip', '9_30_test_set.zip', 'aicup_tutorial code.zip',
            'evaluation_kit.zip', 'SolarDefectDataset_supplement.zip']


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    dest = ROOT / 'work/deliverables'
    dest.mkdir(parents=True, exist_ok=True)
    bundle = dest / 'solar_lab_bundle.zip'
    files = sorted((ROOT / 'src').glob('*.py')) + sorted((ROOT / 'tests').glob('*.py'))
    files += [ROOT / x for x in ['README.md', 'RESOURCES.md', 'LAB_GPU_START.md']]
    with ZipFile(bundle, 'w', ZIP_DEFLATED) as z:
        for path in files:
            z.write(path, path.relative_to(ROOT).as_posix())
        z.writestr('lab_source_manifest.json', json.dumps({
            p.relative_to(ROOT).as_posix(): digest(p) for p in files}, indent=2))
    inventory = {p.name: {'bytes': p.stat().st_size, 'sha256': digest(p)}
                 for p in [*(ROOT / 'data/raw' / name for name in ARCHIVES), bundle]}
    (dest / 'lab_inputs.json').write_text(json.dumps(inventory, indent=2), encoding='utf-8')
    print('Prepared', len(inventory), 'files;', sum(v['bytes'] for v in inventory.values()), 'bytes')


if __name__ == '__main__':
    main()
