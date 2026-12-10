#!/usr/bin/env bash
# 從 Release 的中間預測檔逐位元重現最終提交（只需 CPU，4 核約 30 秒）。
# 需求：data/9_30_test_set/test/IR/image/*.jpg（官方測試集）、
#       data/evaluation_kit/author-kit_1012/（官方 evaluation kit）、
#       release/ 內已下載並核對 SHA256SUMS.txt 的檔案（見 README）。
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONIOENCODING=utf-8
R=release
KIT=data/evaluation_kit/author-kit_1012
TEST=data/9_30_test_set
CLU=data_manifests/test_clusters.json
MAT=$R/reason_matrix.json
OUT=outputs; mkdir -p "$OUT"
rm -f "$OUT"/*.json

check() { echo "$2  $1" | sha256sum -c -; }

# S11：灰階 IR 一致性規則的分類決策重播（V76）
python scripts/restore_ir_shot.py --reference $R/stage_E6_S10.json --matrix $MAT \
  --audit $R/stage_S11_audit.json --out $OUT/s11_raw.json
python scripts/merge_dual_payload.py --ir $OUT/s11_raw.json --eo $R/stage_E6_S10.json \
  --reference $R/stage_E6_S10.json --kit $KIT --matrix $MAT --clusters $CLU --test-root $TEST \
  --out $OUT/stage_S11.json --manifest $OUT/stage_S11.manifest.json
check $OUT/stage_S11.json 9e10ed2cba757e90f5d48f9aa94bcb6ba322958aced1b784caa89cd071e71dca

# S12＋E7：偽彩色取 S10、灰階取 S11、EO 遮罩 TTA（V77）
python scripts/merge_dual_payload.py --ir $OUT/stage_S11.json --ir-palette $R/stage_E6_S10.json \
  --eo $R/eo_mask_tta.json --reference $R/stage_E6_S10.json --kit $KIT --matrix $MAT \
  --test-root $TEST --clusters $CLU --out $OUT/stage_S12_E7.json --manifest $OUT/stage_S12_E7.manifest.json
check $OUT/stage_S12_E7.json 40e4a50ad29da4603a627ba688ad84f2d5bf3a0cc8b0d2dca4ff8c4e73c6c76a

# E8：EO 雙解析度角點中點（V78）
python scripts/merge_dual_payload.py --ir $R/v78_gray_input.json --ir-palette $R/v78_palette_input.json \
  --eo $R/v77_half_internal.json --reference $OUT/stage_S12_E7.json --kit $KIT --matrix $MAT \
  --test-root $TEST --clusters $CLU --lock-rare-reasons \
  --out $OUT/stage_E8.json --manifest $OUT/stage_E8.manifest.json
check $OUT/stage_E8.json 55a81c574d4174a28fafe1c3796f39b41af9863dec13a10d95112e7e561b9d8e

# 最終合檔：IR 取 S12、EO 取 E8
python scripts/assemble_v81.py --v77 $OUT/stage_S12_E7.json --v78 $OUT/stage_E8.json --kit $KIT \
  --out $OUT/submission_final.json --manifest $OUT/submission_final.manifest.json
check $OUT/submission_final.json bae664d2b347d8608d29d755fee81d0ade57de9edb839d620dc5204724d224fe
echo "最終提交重現成功：$OUT/submission_final.json"
