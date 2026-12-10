"""Verify and stage official archives on Linux, then install an isolated CUDA environment."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def extract(archive, destination):
    destination.mkdir(parents=True, exist_ok=True)
    root = destination.resolve()
    with zipfile.ZipFile(archive) as z:
        for entry in z.infolist():
            target = (root / entry.filename).resolve()
            if not target.is_relative_to(root):
                raise ValueError(f'Archive path outside destination: {entry.filename}')
            if (entry.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError(f'Archive symlink: {entry.filename}')
        z.extractall(root)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--stage-only', action='store_true')
    args = ap.parse_args()
    root = args.root.resolve()
    incoming = root / 'incoming'
    inventory = json.loads((incoming / 'lab_inputs.json').read_text())
    report = {}
    for name, info in inventory.items():
        path = incoming / name
        assert path.is_file() and path.stat().st_size == info['bytes'], name
        assert digest(path) == info['sha256'], f'SHA-256 mismatch: {name}'
        print('VERIFIED', name, flush=True)
        report[name] = info
    # Separate new staging from source archives and any previous experiment outputs.
    project = root / 'project'
    for name, dest in [
        ('solar_lab_bundle.zip', project),
        ('9_16_train_set.zip', project / 'data'),
        ('9_30_test_set.zip', project / 'data'),
        ('evaluation_kit.zip', project / 'data/evaluation_kit'),
        ('SolarDefectDataset_supplement.zip', project / 'data/supplement'),
        ('aicup_tutorial code.zip', root / 'official'),
    ]:
        marker = root / ('staged_' + inventory[name]['sha256'] + '.json')
        if not marker.exists():
            extract(incoming / name, dest)
            marker.write_text(json.dumps({'archive': name, 'destination': str(dest)}))
        print('STAGED', name, flush=True)
    (root / 'verified_inputs.json').write_text(json.dumps(report, indent=2))
    if args.stage_only:
        return
    env = root / '.venv'
    if not (env / 'bin/python').exists():
        subprocess.run([sys.executable, '-m', 'venv', str(env)], check=True)
    py = str(env / 'bin/python')
    def run(*command):
        print('RUN', *command, flush=True)
        subprocess.run(command, check=True)
    run(py, '-m', 'pip', 'install', '--upgrade', 'pip')
    run(py, '-m', 'pip', 'install', 'torch==2.11.0', 'torchvision==0.26.0',
        '--index-url', 'https://download.pytorch.org/whl/cu130')
    # Keep the official Torch version and avoid changing system Python or its packages.
    req = root / 'official/aicup_pv_baseline/requirements.txt'
    requirements = []
    for line in req.read_text().splitlines():
        entry = line.split('#', 1)[0].strip()
        if entry and entry.split('==')[0].lower() not in {'torch', 'torchvision', 'peft'}:
            requirements.append(entry)
    run(py, '-m', 'pip', 'install', *requirements, 'ultralytics==8.4.198',
        'timm==1.0.30', 'scikit-learn==1.6.1', 'shapely==2.2.0')
    run(py, '-c', 'import torch; assert torch.cuda.is_available(); '
        'x=torch.randn(256,256,device="cuda"); y=x@x; torch.cuda.synchronize(); '
        'print("CUDA_OK",torch.__version__,torch.cuda.get_device_name(0),y.shape)')
    freeze = subprocess.check_output([py, '-m', 'pip', 'freeze'], text=True)
    (root / 'environment.txt').write_text(freeze)
    (root / 'setup_complete.json').write_text(json.dumps({'status': 'ready', 'python': py}))
    print('SETUP_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
