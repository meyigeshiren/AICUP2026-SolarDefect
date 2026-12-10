# AI CUP 2026 太陽能板瑕疵檢測與根因分析 — TEAM_12334

本 repo 是本隊最終提交（Private 0.8394962，Public 0.8781654）的完整程式碼。最終提交檔 SHA-256：

```
bae664d2b347d8608d29d755fee81d0ade57de9edb839d620dc5204724d224fe
```

系統分成 IR（熱影像）與 EO（可見光）兩條分支，逐步增量建立；每一步的程式、權重、輸入與輸出 SHA-256 列在 [docs/PIPELINE.md](docs/PIPELINE.md)。方法細節見最終報告。

## 1. 三種重現層級

| 層級 | 內容 | 需求 | 時間 | 結果 |
| --- | --- | --- | --- | --- |
| A. 合檔重播（建議審查先跑） | 從 Release 的模型輸出，重跑最後四步（S11、S12＋E7、E8、最終合檔） | CPU、約 2 GB 記憶體 | 約 3 分鐘 | **逐位元相同**（每步核對 SHA-256） |
| B. 推論 | 用 Release 的權重對測試集推論，再依 PIPELINE.md 逐步套用後處理 | 1 張 GPU（≥16 GB 建議） | 見報告「壹、4」 | 與原輸出相同或極接近（見第 6 節） |
| C. 重新訓練 | 依 PIPELINE.md 的設定重新訓練所有模型 | 1 張 GPU | 見報告「伍」 | 有隨機差異（見第 6 節） |

## 2. 環境與安裝

開發環境：Ubuntu＋Python 3.12、PyTorch 2.11.0（CUDA 13.0）、Ultralytics 8.4.198、timm 1.0.30。完整清單在 `requirements.txt`（由開發機 `pip freeze` 匯出）。

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # 層級 B、C
# 只跑層級 A 時，以下套件就足夠：
pip install numpy==2.2.6 shapely==2.2.0 opencv-python-headless scipy==1.18.1 pillow scikit-learn==1.6.1
```

Google Colab：開啟 `notebooks/reproduce_colab.ipynb`，依說明掛載資料後執行全部儲存格（層級 A）。

## 3. 資料放置

官方資料與 evaluation kit 請由競賽平台下載（依主辦單位規定不隨本 repo 散布）。目錄結構：

```
data/
  9_16_train_set/train/{EO,IR}/{image,label}/...     # 官方訓練集（層級 C）
  9_30_test_set/test/{EO,IR}/image/test_001.jpg ...  # 官方測試集
  evaluation_kit/author-kit_1012/                    # 官方 kit：make_submission.py、test_images.csv
release/                                             # 從本 repo Release 下載的檔案（見下）
```

Release `final-assets` 內容（下載後執行 `sha256sum -c ../release_SHA256SUMS.txt（在 release/ 內執行）`）：

- 中間預測檔：`stage_E6_S10.json`、`stage_S11_audit.json`、`eo_mask_tta.json`、`v78_gray_input.json`、`v78_palette_input.json`、`v77_half_internal.json`、`reason_matrix.json`
- 參考輸出：`stage_S11.json`、`stage_S12_E7.json`、`stage_E8.json`、`submission_final.json`
- 各步驟歷史輸出：各階段 `v*.json`、`submission_*.json`
- 權重：`*.pt`、`*.zip`、`*_args.yaml`（對應表見 docs/PIPELINE.md）

## 4. 指令

### 4.1 層級 A：重現最終提交

```bash
bash reproduce/replay_final.sh
# 預期輸出：outputs/submission_final.json，SHA-256 bae664d2…，並印出「最終提交重現成功」
```

腳本逐步核對 4 個 SHA-256，任何一步不符就停止。

### 4.2 層級 B：只用已訓練權重推論

```bash
# IR 模組偵測（YOLO11l-seg 960，全資料）
python scripts/swap_ir_geometry.py --base release/v16_palette_offset_rule.json \
  --raw <ir_detector_raw.json> --out outputs/S5.json
# EO 新增裂痕偵測器（zoom / transplant / testbg），各自推論後以聯集加入
python scripts/swap_eo_detector.py --base <上一步.json> --raw <eo_raw.json> --mode union \
  --crack-threshold 0.85 --out outputs/E6.json
# IR 熱點分類器重排（偽標籤第 1–3 輪）
python scripts/test_track_pseudo.py ... --classifier release/ir_cls_round3_tiny0.pt ...
```

各步驟的完整參數見 [docs/PIPELINE.md](docs/PIPELINE.md)。【待補：逐步可執行指令】

### 4.3 層級 C：重新訓練

```bash
# IR 模組偵測器（全資料）
python scripts/lab_ir_detector.py --mod IR --all --model yolo11l-seg.pt --imgsz 960 --epochs 80 --batch 8 --out runs/ir_l960_all
# 裂痕移植合成資料＋EO 偵測器
python scripts/crack_transplant.py --train-dir <yolo_eo_train> --images 600 --seed 0
python scripts/lab_ir_detector.py --mod EO --all --model yolo11m-seg.pt --imgsz 1280 --epochs 40 --batch 2 --mosaic 0 --out runs/eo_transplant_all
# 測試背景 copy-paste（背景位置取自系統自己的預測框，不使用任何答案）
python scripts/make_test_targets.py --submission release/v60_v53_round3_mmd_ens.json --test-root data/9_30_test_set --out work/test_targets
python scripts/crack_transplant.py --train-dir <yolo_eo_train> --target-dir work/test_targets --images 600 --seed 0
```

【待補：IR 分類器三輪自訓、MMD、一致性規則的完整指令】

## 5. 預期輸出

- `outputs/submission_final.json`：官方格式提交檔，1,392 張影像、65,521 個物件（64,067 正常面板、1,381 熱點、73 裂痕）。
- `outputs/*.manifest.json`：每一步的輸入雜湊、變動統計與官方格式檢查結果。

## 6. 隨機性與差異範圍

- 層級 A 不含隨機性，輸出逐位元相同（已在乾淨的 Linux 環境驗證）。
- 層級 B：YOLO 與 ConvNeXt 推論在不同 GPU／CUDA 版本可能有浮點差異，接近門檻的少數模組可能改變判定。
- 層級 C：訓練使用固定 seed（YOLO seed 42；分類器 seed 0/1/2），但 cuDNN 非決定性運算仍會造成差異。比賽期間同設定換 seed 的留出 AP 差異很大（例如 G04 熱點 AP 0.55 vs 0.05），所以重新訓練的結果可能與原權重有明顯差距。這也是我們提供原權重與中間輸出的原因。

## 7. 硬體與時間

【待補：開發機規格與實測時間】

## 8. 授權

本 repo 程式碼以 AGPL-3.0 釋出（因使用 Ultralytics YOLO，AGPL-3.0）。外部資源與授權見最終報告「捌」。官方資料、官方 baseline 權重（PRB-FPN、Qwen）依主辦單位規定，不隨本 repo 散布。
