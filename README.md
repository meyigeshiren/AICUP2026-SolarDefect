# AI CUP 2026 太陽能板瑕疵檢測與根因分析 — TEAM_12334

本 repo 是本隊最終提交（Private 0.8394962，Public 0.8781654）的完整程式碼。最終提交檔 SHA-256：

```
bae664d2b347d8608d29d755fee81d0ade57de9edb839d620dc5204724d224fe
```

系統分成 IR（熱影像）與 EO（可見光）兩條分支，逐步增量建立；每一步的程式、權重、輸入與輸出 SHA-256 列在 [docs/PIPELINE.md](docs/PIPELINE.md)。方法細節見最終報告。

## 1. 三種重現層級

| 層級 | 內容 | 需求 | 時間 | 結果 |
| --- | --- | --- | --- | --- |
| A. 合檔重播（建議審查先跑） | 從 Release 的模型輸出，重跑最後四步（S11、S12＋E7、E8、最終合檔） | CPU、約 2 GB 記憶體 | 約 30 秒（4 核 CPU 實測 29 秒） | **逐位元相同**（每步核對 SHA-256） |
| B. 推論 | 用 Release 的權重對測試集推論，再依 PIPELINE.md 逐步套用後處理 | 1 張 GPU（≥16 GB 建議） | 見報告「壹、4」 | 與原輸出相同或極接近（見第 6 節） |
| C. 重新訓練 | 依 PIPELINE.md 的設定重新訓練所有模型 | 1 張 GPU | 見報告「伍」 | 有隨機差異（見第 6 節） |

## 2. 環境與安裝

開發環境：Ubuntu＋Python 3.12、PyTorch 2.11.0（CUDA 13.0）、Ultralytics 8.4.198、timm 1.0.30。完整清單在 `requirements.txt`（由開發機 `pip freeze` 匯出）。

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu130   # 層級 B、C（torch 2.11.0+cu130）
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

各步驟使用的程式、權重與輸出 SHA-256 見 [docs/PIPELINE.md](docs/PIPELINE.md)；每支程式的完整參數可用 `python scripts/<程式>.py --help` 查看。

**說明**：比賽期間系統是逐步增量建立的，早期步驟（S1–S10、E1–E6）當時的完整命令列沒有逐字保存。上面的指令依程式參數整理而成，沒有逐一重新執行驗證。逐位元驗證過的是層級 A（從 Release 的中間輸出重跑最後四步）。各步驟的歷史輸出都放在 Release，可用 SHA-256 逐步核對。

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
# IR 熱點分類器（ConvNeXt-Tiny／Small，第 3 輪自我訓練＋MMD 0.01，seed 0/1/2）
# 偽標籤清單：data_manifests/pseudo_labels/round3_test_crops.csv（只有檔名，需補上裁切圖資料夾，見該資料夾 README）
# 參數取自權重檔內嵌的 args；Small 版另加 --backbone convnext_small.fb_in22k_ft_in1k。
# --all 沒有驗證集，每個 epoch 結束都覆寫權重，所以最終權重就是第 12 epoch。
python src/train_cls.py --mod IR --all --binary --balance-causes --input-mode absolute --normals-per-epoch 4000 \
  --min-resolution 0.5 --seed 0 --extra-index <round3 偽標籤索引> --extra-per-epoch 400 \
  --mmd-index <測試裁切索引> --mmd-weight 0.01 --out runs/round3/tiny0
# 灰階一致性規則：三個 seed 的逐站留出（LOSO）規則評估
python scripts/eval_ir_consistency.py --scores <...> --runs <...> --prior <...> --pairs <...> --out work/ir_consistency
# 套用到測試集：check_ir_consistency_test.py 產生測試集決策，restore_ir_shot.py＋merge_dual_payload.py 寫回提交檔（層級 A 的 S11 即從此步的決策重播）
python scripts/check_ir_consistency_test.py --views <...> --v70 <...> --loso <...> --clusters data_manifests/test_clusters.json \
  --pairs <...> --base-reference <...> --self-reference <...> --reason-eo <...> --matrix <...> \
  --test-root data/9_30_test_set --test-list <...> --out work/ir_consistency_test.json \
  --candidate work/stage_S11_candidate.json --official-kit data/evaluation_kit/author-kit_1012
```

訓練超參數（優化器、學習率、epoch、seed、擴增）整理在最終報告「伍」的表格。同樣地，這些指令依程式參數整理，未逐一重跑驗證。

## 5. 預期輸出

- `outputs/submission_final.json`：官方格式提交檔，1,392 張影像、65,521 個物件（64,067 正常面板、1,381 熱點、73 裂痕）。
- `outputs/*.manifest.json`：每一步的輸入雜湊、變動統計與官方格式檢查結果。

## 6. 隨機性與差異範圍

- 層級 A 不含隨機性，輸出逐位元相同（已在乾淨的 Linux 環境驗證）。
- 層級 B：YOLO 與 ConvNeXt 推論在不同 GPU／CUDA 版本可能有浮點差異，接近門檻的少數模組可能改變判定。
- 自製合成資料（裂痕移植、測試背景 copy-paste，各以 `--images 600 --seed 0` 產生）當時沒有保存圖檔，可依第 4.3 節的指令重新產生。`scripts/crack_transplant.py` 的亂數只來自 `--seed`。已驗證的範圍：`tests/test_crack_transplant.py` 用小型合成圖測兩種模式（訓練背景、`--target-dir` 目標背景），同 seed 兩次輸出逐位元相同、換 seed 內容不同；另用 45 張官方 EO 訓練圖在同一環境（OpenCV 5.1.0）各跑兩次 60 張（訓練背景模式，以及用同一批訓練圖代替測試背景的 `--target-dir` 模式），雜湊相同。不同機器的 OpenCV 建置或 JPEG 編碼器不同時，圖檔位元組可能不同。
- 分類器自我訓練第 2、3 輪的偽標籤清單放在 `data_manifests/pseudo_labels/`；第 1 輪清單沒有保存。
- 層級 C：訓練使用固定 seed（YOLO seed 42；分類器 seed 0/1/2），但 cuDNN 非決定性運算仍會造成差異。比賽期間同設定換 seed 的留出 AP 差異很大（例如 G04 熱點 AP 0.55 vs 0.05），所以重新訓練的結果可能與原權重有明顯差距。這也是我們提供原權重與中間輸出的原因。

## 7. 硬體與時間

| 項目 | 規格 |
| --- | --- |
| 訓練與推論主機 | AMD Ryzen 7 9700X（8 核 16 執行緒）、64 GB RAM、NVIDIA GeForce RTX 5080 16 GB、Ubuntu 24.04.3 LTS |
| 層級 A 驗證環境 | 雲端 Linux 容器，4 核 CPU，無 GPU |

訓練時間（取自訓練紀錄：Ultralytics `results.csv`、run.log 與權重檔寫入時間）：

| 工作 | 時間 | GPU 記憶體峰值 |
| --- | --- | --- |
| 第一階段 IR YOLO11m-seg 640（Kaggle T4），50 epoch 上限、patience 15，第 24 epoch 停止 | 0.49 小時 | 未記錄 |
| 第一階段 IR ConvNeXt-Tiny 熱點分類器＋溫度模型（Kaggle T4），12 epoch | 9 分 44 秒（整個 notebook） | 未記錄 |
| EO 幾何教師 YOLO11m-seg 1280（DGX Spark GB10），20 epoch | 0.62 小時 | 未記錄 |
| EO 輪廓教師 YOLO11l-seg 1280，60 epoch | 1.26 小時 | 未記錄 |
| IR YOLO11l-seg 960，全資料 80 epoch | 1.53 小時 | 約 15 GB |
| EO YOLO11m-seg 1280，zoom，40 epoch | 1.10 小時 | 約 14.2 GB |
| EO YOLO11m-seg 1280，裂痕移植，40 epoch | 0.89 小時 | 約 7.8 GB |
| EO YOLO11m-seg 1280，測試背景 copy-paste，40 epoch | 0.99 小時 | 未記錄 |
| IR ConvNeXt-Tiny 全資料基礎分類器 ×3，各 12 epoch | 每個約 1.4 分鐘（依檔案時間推估） | 未記錄 |
| IR ConvNeXt 分類器第 3 輪（Tiny×3、Small×3，各 12 epoch） | Tiny 每個約 2.7 分鐘、Small 每個約 4 分鐘 | 未記錄 |

推論全部測試影像（EO、IR 各 696 張）的實測，2026/12/11 在上表的 RTX 5080 主機上跑一次，CPU 限 8 核：

```bash
bash tools/report/run_bench.sh   # 等 GPU 連續 3 分鐘沒有其他程序才開始；資料夾位置見腳本開頭的 BENCH_ROOT
```

| 項目 | 實測值 |
| --- | --- |
| 推論總時間（含模型載入 28.1 秒） | 4,213.9 秒（約 70 分鐘） |
| 平均每張影像（1,392 張） | 3.03 秒（每組 EO＋IR 6.05 秒） |
| 推論時最大 GPU 記憶體 | 4,280 MiB（NVML，含 CUDA context；EO 輪廓教師階段） |
| 最耗時的部分 | 四組 IR 分類器共 3,169 秒，瓶頸在 CPU 裁切 28,232 個模組 |
| 層級 A 合檔重播（CPU，最後四步） | 29 秒 |

各階段明細在 `docs/benchmark/bench_20261211.json`。這份量測依最終提交實際用到的每個推論呼叫，以原腳本的設定逐一重跑（`tools/report/bench_inference.py` 開頭有完整說明），不含步驟之間的規則後處理。量測時主機上有其他使用者的 CPU 工作同時執行（系統負載約 13–16／16）。

## 8. 授權

本 repo 程式碼以 AGPL-3.0 釋出（因使用 Ultralytics YOLO，AGPL-3.0）。外部資源與授權見最終報告「捌」。官方資料、官方 baseline 權重（PRB-FPN、Qwen）依主辦單位規定，不隨本 repo 散布。
