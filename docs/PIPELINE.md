# 最終提交（Private 0.8394962）的完整產生鏈

最終提交檔 `submission_final.json`，SHA-256：

```
bae664d2b347d8608d29d755fee81d0ade57de9edb839d620dc5204724d224fe
```

系統是逐步增量建立的：每一步讀入上一步的提交檔，只改動一個模組（例如換熱點分類器、加入新的裂痕偵測器、修正幾何），再輸出新的提交檔並通過官方格式檢查。下表列出最終提交的祖先鏈。每一步的輸出檔都以 SHA-256 記錄，並放在本 repo 的 Release，可以逐步核對。

「Public」欄是該步上傳後的官方 Public 分數；沒上傳過的步驟留空。

## IR 分支（熱點與 IR 模組框）

| 步驟 | 改動 | 主要程式 | 模型／權重 | 輸出 SHA-256（前 8 碼） | Public |
| --- | --- | --- | --- | --- | --- |
| S1 | IR 模組偵測＋ConvNeXt 熱點分類＋溫度模型融合 | `scripts/ir_fusion_candidate.py` | `ir_yolo11m_seg_640.pt`、`ir_convnext_all.pt`、溫度 logistic 模型 | 2f6d3143 | 0.6829 |
| S2 | 640 判熱點、轉移到 960 多邊形（`--ir-mode 640-to-960`） | 同上 | 同上＋960 偵測器 | abac47f6 | 0.6867 |
| S3 | 物理規則根因句 | `scripts/rule_reason_candidate.py` | 無（規則） | — | — |
| S4 | 偽彩色畫面融合門檻 −0.5（`--palette-offset -0.5`） | `scripts/ir_fusion_candidate.py` | 同 S2 | e3b0a9d0 | 0.7512 |
| S5 | 改用全資料 YOLO11l-seg 960 的多邊形，熱點決策一對一轉移 | `scripts/swap_ir_geometry.py` | `ir_yolo11l_seg_960_all.pt` | 22cf412b | 0.7632 |
| S6 | IR 多邊形外擴 0.5 px | `scripts/expand_ir_polygons.py` | 無 | bd479d13 | 0.8295 |
| S7 | 多視角配對與多數決 | `scripts/multiview_pairs.py`、`scripts/multiview_vote.py` | 無（SIFT＋RANSAC） | 2861b936 | 0.8379 |
| S8 | 第 1 輪多視角偽標籤自我訓練，依畫面類型固定數量重新排名 | `scripts/test_track_pseudo.py`、`src/train_cls.py` | `round1_tiny_s{0,1,2}.pt` | 1af1b684 | 0.8662 |
| S9 | 第 2 輪 | 同上 | `round2_tiny_s{0,1,2}.pt` | 7dccbaa3 | — |
| S10 | 第 3 輪＋MMD 0.01＋Tiny×3／Small×2 集成 | 同上（`--mmd 0.01`） | `round3_{tiny0,tiny1,tiny2,small0,small1}.pt` | 2c6e5a82 | 0.8703 |
| S11 | 灰階畫面：3 seed 一致性規則＋本站 Otsu 切點 | `scripts/score_ir_detector_crops.py`、`scripts/eval_ir_consistency.py`、`scripts/check_ir_consistency_test.py`、`scripts/restore_ir_shot.py` | 九個分類器評分：`ir_cls_base_all_seed{0,1,2}.pt`（全資料、無偽標籤）、`round3_{tiny0,tiny1,tiny2,small0,small1,small2}.pt`；`codex_ir_consistency/*` | 9e10ed2c | 0.8647 |
| S12 | 偽彩色取 S10 的排名、灰階取 S11（自動辨色表） | `scripts/merge_dual_payload.py` | 無 | 40e4a50a | 0.8758 |

最終提交的 IR 部分 = S12 的 IR（逐物件相同）。

## EO 分支（模組框與裂痕）

| 步驟 | 改動 | 主要程式 | 模型／權重 | 輸出 SHA-256 | Public |
| --- | --- | --- | --- | --- | --- |
| E1 | 官方 PRB-FPN 偵測，裂痕門檻 0.70；裂痕根因用官方 Qwen（snap） | `scripts/eo_crack_threshold_candidate.py`、官方 baseline | 官方 PRB-FPN、官方 Qwen | 4f771785 | 0.7012 |
| E2 | ＋zoom-out 偵測器 15 個新裂痕（聯集） | `scripts/zoom_out_augment.py`、`scripts/swap_eo_detector.py --mode union` | `eo_zoom_all.pt` | 94c3ba39 | 0.7649 |
| E3 | ＋裂痕移植偵測器 ≥0.85 | `scripts/crack_transplant.py`、`scripts/swap_eo_detector.py` | `eo_transplant_all.pt` | 6ec36a18 | 0.7997 |
| E4 | 新增裂痕改用 maximin 句 | `scripts/eo_added_crack_reasons.py --mode hedge` | 無 | 1fae4f56 | 0.8239 |
| E5 | EO 斜四邊形角點 | `scripts/eo_oriented_corners.py` | 全資料 EO YOLO11l-seg 的輸出 | 528035f8 | 0.8347 |
| E6 | ＋測試背景 copy-paste 偵測器 ≥0.85（4 個新裂痕） | `scripts/make_test_targets.py`、`scripts/crack_transplant.py --target-dir`、`scripts/swap_eo_detector.py` | `eo_testbg_all.pt` | 733af835 | 0.8753 |
| E7 | 正常模組遮罩 TTA（原圖＋水平翻轉） | `scripts/panel_mask_fusion.py` | `eo_geometry_teacher_seed42.pt` | 40e4a50a | 0.8758 |
| E8 | 雙解析度角點中點 | `scripts/merge_dual_payload.py` | 無 | 55a81c57 | 0.8779 |

最終提交的 EO 部分 = E8 的 EO（逐物件相同）。

## 最終合檔

`scripts/assemble_v81.py` 取 S12 的 696 張 IR、E8 的 696 張 EO，輸出最終提交檔並跑官方格式檢查，SHA-256 `bae664d2…`。

註：E1–E6 與 S1–S10 在比賽時是同一個提交檔一起演進（例如 E6 與 S10 都在 SHA 733af835 的檔裡）。上表把它們按模態拆開，方便閱讀。
