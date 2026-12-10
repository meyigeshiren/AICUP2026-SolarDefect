#!/usr/bin/env bash
# Train both RGB context students with V77-consistent cross-photo supervision.
set -euo pipefail
solar="$HOME/SolarDefect"
control="$solar/runs/sprint_20261202/control"
cd "$solar/runs/sprint_20261203/ir_v77"
export PYTHONPATH="$control/code/src:$control/code/scripts:$solar/project/src:$solar/project/scripts"
export HF_HOME="$solar/hf-cache"
py="$solar/.venv-x86/bin/python"
base=v77_v70palette_v76gray_eo_panel_tta.json
images="$solar/project/data/9_30_test_set/test/IR/image"
exec 9>>"$control/queue/pilots.lock"
flock 9
sha256sum -c inputs.sha256
for arm in convnext dino; do
    if [[ "$arm" == convnext ]]; then
        weights="$HF_HOME/hub/models--timm--convnext_large.fb_in22k_ft_in1k/snapshots/dc2e53fad264aa1fb4e5940e0d1c9b79ac6e0854/model.safetensors"
        batch=12
    else
        weights="$HF_HOME/hub/models--timm--vit_large_patch14_dinov2.lvd142m/snapshots/4741e1cafbf45415e77074bb0cb42dba76c8684a/model.safetensors"
        batch=6
    fi
    if [[ ! -s "$arm/last.pt" ]]; then
        "$py" -u "$control/code/src/train_cls_v2.py" --all --backbone "$arm" --weights "$weights" \
            --train-root "$solar/project/data/9_16_train_set/train" \
            --groups "$solar/project/data/supplement/SolarDefectDataset_supplement/train_groups.csv" \
            --pseudo-base "$base" --pseudo-images "$images" --pseudo-pairs "$solar/v44/pairs_test.json" \
            --teacher-scores v77_multiview_teacher.json --color-prob .55 --mmd-weight .01 \
            --pseudo-per-class 240 --size 224 --seed 0 --epochs 4 --batch "$batch" --workers 4 \
            --normals-per-epoch 1800 --out "$arm"
    fi
done
for arm in convnext dino; do
    if [[ ! -s "$arm.test.json" ]]; then
        "$py" -u "$control/code/scripts/score_ir_context.py" score --checkpoint "$arm/last.pt" \
            --base "$base" --images "$images" --sites "$solar/diag_phase1/clusters/test_clusters.json" \
            --batch 12 --out "$arm.test.json"
    fi
done
