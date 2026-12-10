"""Prepare official-weight inference on Colab; never executes local GPU work."""
import json
from pathlib import Path
from textwrap import dedent

ROOT = Path(__file__).resolve().parents[1]
cells = []


def cell(kind, source):
    source = dedent(source).strip()
    item = dict(cell_type=kind, metadata={}, source=source)
    if kind == 'code':
        compile(source, '<colab-cell>', 'exec')
        item.update(outputs=[], execution_count=None)
    cells.append(item)


cell('markdown', '''
# 官方權重對照：免費 Colab 推論
使用官方 PRB-FPN 與已微調 Qwen 權重，不重新訓練、不使用付費 API、不自動提交排行榜。
先選「執行階段 → 變更執行階段類型 → 免費 GPU」。
資料留在自己的私人 Drive；官方 ZIP 含權重，請勿公開分享。
這是建立參考結果的流程，不保證達到 0.90。
''')
cell('code', '''
from google.colab import drive
from pathlib import Path
import sys, subprocess, zipfile, hashlib, json, datetime, os, shutil
import torch
assert torch.cuda.is_available(), '請先切換到免費 GPU 執行階段'
print('GPU:', torch.cuda.get_device_name(0), 'torch:', torch.__version__)
drive.mount('/content/drive')
DRIVE = Path('/content/drive/MyDrive/SolarDefect')
assert DRIVE.is_dir(), DRIVE
RUN = DRIVE / 'cloud_runs' / (datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d_%H%M%S') + '_official_reference')
RUN.mkdir(parents=True, exist_ok=False)
BASE = Path('/content/solar_official_reference')
BASE.mkdir(exist_ok=True)
def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()
def extract(archive, destination):
    destination.mkdir(parents=True, exist_ok=True)
    root = destination.resolve()
    with zipfile.ZipFile(archive) as z:
        for member in z.infolist():
            assert (root / member.filename).resolve().is_relative_to(root), member.filename
        z.extractall(root)
''')
cell('markdown', '''
若 Drive 的 SolarDefect 資料夾尚無 `aicup_tutorial code.zip`，下格會顯示上傳按鈕。
請選電腦上的同名官方 ZIP（約 952 MB）。已放在 Drive 則直接使用。
''')
cell('code', '''
archive = DRIVE / 'aicup_tutorial code.zip'
if not archive.is_file():
    from google.colab import files
    os.chdir('/content')
    uploaded = files.upload()
    assert 'aicup_tutorial code.zip' in uploaded, '請選官方 aicup_tutorial code.zip'
    archive = Path('/content/aicup_tutorial code.zip')
    assert archive.is_file()
    del uploaded
extract(archive, BASE)
PROJECT = BASE / 'aicup_pv_baseline'
assert (PROJECT / 'pipeline.py').is_file()
assert (PROJECT / 'weights/qwen_reason/model.safetensors').is_file()
provenance = {'archive_sha256': digest(archive), 'torch': torch.__version__,
              'gpu': torch.cuda.get_device_name(0), 'python': sys.version,
              'training': False, 'leaderboard_upload': False}
(RUN / 'provenance.json').write_text(json.dumps(provenance, indent=2))
print('官方程式與兩個模型已解開；報告目錄：', RUN)
''')
cell('markdown', '''
安裝官方套件版本，保留 Colab 現有 GPU PyTorch；用版本約束避免依賴套件替換它。
若安裝失敗，保留錯誤訊息並停在這格，不改用本地 GPU。
''')
cell('code', '''
import importlib.metadata as metadata
constraints = BASE / 'colab_torch_constraints.txt'
constraints.write_text(''.join(f'{name}=={metadata.version(name)}\\n' for name in ['torch', 'torchvision']))
requirements = []
for line in (PROJECT / 'requirements.txt').read_text().splitlines():
    entry = line.split('#', 1)[0].strip()
    if entry and entry.split('==')[0].lower() not in {'torch', 'torchvision', 'peft'}:
        requirements.append(entry)
req = BASE / 'inference_requirements.txt'
req.write_text('\\n'.join(requirements) + '\\n')
subprocess.run([sys.executable, '-m', 'pip', 'install', '-r', str(req), '-c', str(constraints)], check=True)
freeze = subprocess.check_output([sys.executable, '-m', 'pip', 'freeze'], text=True)
(RUN / 'environment.txt').write_text(freeze)
''')
cell('code', '''
DATA = BASE / 'datasets'
archives = [
    ('9_16_train_set.zip', DATA, DATA / '9_16_train_set/train'),
    ('9_30_test_set.zip', DATA, DATA / '9_30_test_set/test'),
    ('evaluation_kit.zip', DATA / 'evaluation_kit', DATA / 'evaluation_kit/author-kit_1012'),
]
for filename, destination, expected in archives:
    assert (DRIVE / filename).is_file(), f'缺少 {filename}'
    if not expected.is_dir():
        extract(DRIVE / filename, destination)
    assert expected.is_dir(), expected
TRAIN = DATA / '9_16_train_set/train'
TEST = DATA / '9_30_test_set/test'
counts = {mod: len(list((TEST / mod / 'image').glob('*.jpg'))) for mod in ['EO', 'IR']}
assert all(counts.values()), counts
print('測試影像數', counts)
''')
cell('markdown', '''
以下沿用官方預設偵測門檻及 snap 成因輸出，執行推論與訓練文字候選句整理。
略過訓練和文字代理驗證；最終提交產生步驟與官方既有權重流程相同。
每次建立獨立輸出目錄，結束後保存紀錄、預測和格式檢查結果。
格式通過不代表官方分數。先帶回報告分析，再決定是否使用每日提交機會。
''')
cell('code', '''
OUTPUT = BASE / RUN.name
command = [sys.executable, '-u', str(PROJECT / 'pipeline.py'),
           'ir-norm', 'detect', 'dets', 'sft-data', 'submit',
           '--reason-model', str(PROJECT / 'weights/qwen_reason'),
           '--train-root', str(TRAIN), '--test-root', str(TEST),
           '--work', str(OUTPUT), '--device', '0']
(RUN / 'command.json').write_text(json.dumps(command, indent=2))
env = dict(os.environ, PYTHONUNBUFFERED='1', PYTHONIOENCODING='utf-8', HF_HUB_OFFLINE='1')
with open(RUN / 'pipeline.log', 'w') as log:
    result = subprocess.run(command, cwd=PROJECT, env=env, stdout=log, stderr=subprocess.STDOUT)
if result.returncode:
    print((RUN / 'pipeline.log').read_text()[-12000:])
    raise RuntimeError('官方流程失敗，請保留 pipeline.log；尚無可用提交檔')
candidate = OUTPUT / 'submission.json'
assert candidate.is_file()
checker = DATA / 'evaluation_kit/author-kit_1012/make_submission.py'
checked = subprocess.run([sys.executable, str(checker), '--check', str(candidate)],
                         text=True, capture_output=True)
(RUN / 'format_check.txt').write_text(checked.stdout + checked.stderr)
print(checked.stdout, checked.stderr)
checked.check_returncode()
pred = json.loads(candidate.read_text())
from collections import Counter
labels = Counter(obj['label'] for objects in pred.values() for obj in objects)
summary = {'images': len(pred), 'objects_by_label': dict(labels),
           'submission_sha256': digest(candidate), 'format_check': 'passed',
           'official_score': None, 'status': 'reference_for_review_only'}
assert len(pred) == sum(counts.values()), '影像筆數不符'
for name in ['submission.json', 'detections.json']:
    shutil.copy2(OUTPUT / name, RUN / name)
(RUN / 'summary.json').write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
print('請帶回 summary.json 與 pipeline.log；尚未提交排行榜。', RUN)
''')

notebook = {'cells': cells, 'metadata': {'accelerator': 'GPU', 'kernelspec': {
    'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}},
    'nbformat': 4, 'nbformat_minor': 5}
target = ROOT / 'notebooks/reproduce_official_baseline_colab.ipynb'
target.write_text(json.dumps(notebook, ensure_ascii=False, indent=2), encoding='utf-8')
print(target)
