"""Build the plain-Python Colab notebook without executing any GPU code."""
import json
from pathlib import Path
from textwrap import dedent

ROOT = Path(__file__).resolve().parents[1]
cells = []


def md(source):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": dedent(source).strip()})


def code(source):
    source = dedent(source).strip()
    compile(source, "<notebook-cell>", "exec")
    cells.append({"cell_type": "code", "metadata": {}, "source": source,
                  "outputs": [], "execution_count": None})


md("""
# SolarDefect：免費 Colab 裂痕分類實驗

**已知限制（2026-11-03）：此路線首輪候選官方分數 0.2717813，裂痕與文字仍為 0。
本筆記本保留供研究，暫停提交建議。請先執行 reproduce_official_baseline_colab.ipynb 建立官方權重對照。**

不在筆電執行 GPU。先在「執行階段 → 變更執行階段類型」選 GPU。
將 `solar_cloud_bundle.zip` 與四個官方 zip 放入自己的 Drive `MyDrive/SolarDefect/`。
這份 Notebook 不需 GitHub token、不買計算額度、不自動上傳排行榜。

先跑到第 5 段，帶回 `validation_report.json` 與 `EO_history.json`。
總分 0.90 仍是實驗目標，這份流程不保證達標。
免費 GPU 可用性與時間會浮動，見 [Colab 官方 FAQ](https://research.google.com/colaboratory/faq.html)。
""")
md("1. 掛載 Drive、解開程式套件。壓縮檔含訓練衍生資料，請存於自己的私人 Drive。")
code("""
from pathlib import Path
from google.colab import drive
import os, sys, json, zipfile, hashlib, subprocess, datetime, shutil

drive.mount('/content/drive')
DRIVE = Path('/content/drive/MyDrive/SolarDefect')
ROOT = Path('/content/SolarDefect')
ROOT.mkdir(parents=True, exist_ok=True)

def safe_extract(archive, destination):
    destination.mkdir(parents=True, exist_ok=True)
    base = destination.resolve()
    with zipfile.ZipFile(archive) as z:
        for member in z.infolist():
            target = (base / member.filename).resolve()
            if not target.is_relative_to(base):
                raise ValueError(f'Unsafe archive path: {member.filename}')
        z.extractall(base)

bundle = DRIVE / 'solar_cloud_bundle.zip'
assert bundle.is_file(), f'請先上傳 {bundle}'
safe_extract(bundle, ROOT)
manifest = json.loads((ROOT / 'cloud_manifest.json').read_text())
for name, digest in manifest.items():
    assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, name
os.chdir(ROOT)
os.environ['YOLO_CONFIG_DIR'] = str(ROOT / 'work/ultralytics-config')
os.environ['HF_HOME'] = str(ROOT / 'work/hf-cache')
os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'
print('套件完整性檢查通過', len(manifest), '個檔案')
""")
md("2. 安裝分類、幾何與影像套件，使用 Colab 既有的 CUDA PyTorch。")
code("""
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q',
                'timm>=1.0,<2', 'ultralytics>=8.3,<9',
                'scikit-learn>=1.4,<2', 'shapely>=2,<3', 'opencv-python-headless'], check=True)
import torch
assert torch.cuda.is_available(), '目前沒有 GPU，請先切換 GPU 執行階段；免費 GPU 不可用時稍後再試。'
print(torch.__version__, torch.cuda.get_device_name(0))
RUN_DIR = DRIVE / 'cloud_runs' / datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
RUN_DIR.mkdir(parents=True, exist_ok=True)
(RUN_DIR / 'pip_freeze.txt').write_text(subprocess.check_output([sys.executable, '-m', 'pip', 'freeze'], text=True))
(RUN_DIR / 'cloud_manifest.json').write_text(json.dumps(manifest, indent=2))

def run(*args):
    subprocess.run([sys.executable, '-u', *map(str, args)], check=True)

run('-m', 'unittest', 'discover', '-s', 'tests', '-v')
print('本次輸出：', RUN_DIR)
""")
md("3. 只解開訓練資料與群組表至 Colab 磁碟。原始影像不在 Drive 上逐張讀取。")
code("""
archives = [
    ('9_16_train_set.zip', ROOT / 'data', ROOT / 'data/9_16_train_set/train'),
    ('SolarDefectDataset_supplement.zip', ROOT / 'data/supplement', ROOT / 'data/supplement/SolarDefectDataset_supplement'),
]
for filename, destination, expected in archives:
    assert (DRIVE / filename).is_file(), f'缺少 {filename}'
    if not expected.exists():
        safe_extract(DRIVE / filename, destination)
    assert expected.is_dir(), f'解壓縮後缺少 {expected}'

# 依目前訓練標註重建 holdout GT，不沿用過時標註。
sys.path.insert(0, str(ROOT / 'src'))
import csv
from prepare_data import GROUPS, TRAIN, VAL_GROUPS
groups = {r['frame_id']: r['group'] for r in csv.DictReader(open(GROUPS))}
gt = {}
for mod in ['EO', 'IR']:
    for p in sorted((TRAIN / mod / 'label').glob('*.json')):
        if groups[p.stem] in VAL_GROUPS:
            d = json.loads(p.read_text(encoding='utf-8'))
            gt[f'test/{mod}/image/{p.stem}.jpg'] = [
                {'label': s['label'], 'points': s['points'], 'reason': s.get('reason')}
                for s in d['shapes']]
assert gt, '驗證集為空，請檢查資料解壓縮結構'
cached = json.loads((ROOT / 'work/pred_val_thermal.json').read_text())
assert set(gt) == set(cached), '官方資料可能更新，請回傳此訊息，先重新產生偵測預測。'
(ROOT / 'work/yolo/val_gt.json').write_text(json.dumps(gt, ensure_ascii=False), encoding='utf-8')
run('src/diagnose.py', '--gt', 'work/yolo/val_gt.json', '--pred', 'work/pred_val_thermal.json', '--out', RUN_DIR / 'baseline_report.json')
print('驗證影像', len(gt), '；保留群組', sorted(VAL_GROUPS))
""")
md("""
4. 訓練群組保留的 EO 分類器。第一輪先用 6 epochs、2000 個正常 crop/epoch，
其中 25% 正常訓練 crop 加入程序式玻璃缺損、碎裂或撞擊。驗證 crop 不增強。
最佳驗證 AP 權重每個 epoch 寫入 Drive；斷線保留已存權重，但尚不支援完整 optimizer 續訓。
""")
code("""
TRAINING = RUN_DIR / 'training'
EPOCHS = 6
NORMALS_PER_EPOCH = 2000
SYNTHETIC_RATE = 0.25
BATCH = 32
run('src/train_cls.py', '--mod', 'EO', '--device', 'cuda', '--batch', BATCH,
    '--workers', 2, '--epochs', EPOCHS, '--normals-per-epoch', NORMALS_PER_EPOCH,
    '--synthetic-rate', SYNTHETIC_RATE, '--out', TRAINING)
print('權重：', TRAINING / 'EO.pt')
""")
md("""
5. 使用真實偵測模組驗證，再比較門檻。這裡只評定位與配對覆蓋率，不評文字或冒充官方總分。
候選門檻在同一開發驗證集選出，仍須後續跨群組確認。不要依裁切分類 AP 單獨決定提交。
""")
code("""
run('src/reclassify.py', '--split', 'val', '--base', 'work/pred_val_thermal.json',
    '--cls-eo', TRAINING / 'EO.pt', '--out', RUN_DIR / 'val_debug.json')
run('src/sweep_threshold.py', '--gt', 'work/yolo/val_gt.json',
    '--pred', RUN_DIR / 'val_debug.json', '--baseline', 'work/pred_val_thermal.json',
    '--out', RUN_DIR / 'validation_report.json')
report = json.loads((RUN_DIR / 'validation_report.json').read_text())
print('原始驗證：', report['baseline'])
print('本輪最佳：', report['best'])
print('定位與裂痕是否都改善：', report['improved'])
print('請回傳這兩個檔案：')
print(RUN_DIR / 'validation_report.json')
print(TRAINING / 'EO_history.json')
""")
md("""
6. 選用：確認驗證改善後，才將 RUN_FINAL 改成 True。
以最佳 epoch 數在全部訓練資料重訓，沿用已選門檻，重新分類 v3b 的模組框。
此候選版仍沿用 v3b 的 IR 分類和模組偵測，尚不能解決全部失分。
官方格式檢查通過也不保證分數；不會自動提交。
""")
code("""
RUN_FINAL = False
if not RUN_FINAL:
    print('已略過最終重訓與提交檔產生。先檢查第 5 段報告。')
else:
    report = json.loads((RUN_DIR / 'validation_report.json').read_text())
    assert report['improved'], '驗證尚未改善，先回傳報告，不產生下一版提交。'
    ck = torch.load(TRAINING / 'EO.pt', map_location='cpu')
    final_epochs = ck['epoch']
    del ck
    final_dir = RUN_DIR / 'final'
    run('src/train_cls.py', '--mod', 'EO', '--all', '--device', 'cuda',
        '--batch', BATCH, '--workers', 2, '--epochs', final_epochs,
        '--normals-per-epoch', NORMALS_PER_EPOCH, '--synthetic-rate', SYNTHETIC_RATE,
        '--out', final_dir)
    for filename, destination, expected in [
        ('9_30_test_set.zip', ROOT / 'data', ROOT / 'data/9_30_test_set/test'),
        ('evaluation_kit.zip', ROOT / 'data/evaluation_kit', ROOT / 'data/evaluation_kit/author-kit_1012'),
    ]:
        assert (DRIVE / filename).is_file(), f'缺少 {filename}'
        if not expected.exists():
            safe_extract(DRIVE / filename, destination)
        assert expected.is_dir(), expected
    candidate = RUN_DIR / 'submission_cloud_candidate.json'
    run('src/reclassify.py', '--split', 'test', '--base', 'work/submission_v3b.json',
        '--cls-eo', final_dir / 'EO_all.pt', '--thr-eo', report['best']['threshold'], '--out', candidate)
    run('data/evaluation_kit/author-kit_1012/make_submission.py', '--check', candidate)
    print('僅為候選提交檔，尚未上傳排行榜：', candidate)
""")

notebook = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4"},
             "kernelspec": {"name": "python3", "display_name": "Python 3"}},
            "nbformat": 4, "nbformat_minor": 0}
out = ROOT / "notebooks/colab_free_gpu.ipynb"
out.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print(out)
