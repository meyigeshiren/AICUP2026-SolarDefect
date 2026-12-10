#!/usr/bin/env bash
# One work item per invocation. The shared GPU scheduler owns process launches.
set -euo pipefail

stage=${1:?pass oof, palette, paired, all, test, selftrain, test-self, tent, candidate or candidate-self}
arm=${2:?pass cxl or dino}
site=${3:-G04}
solar="$HOME/SolarDefect"
control="$solar/runs/sprint_20261202/control"
cd "$control"
export PYTHONPATH="$control/code/src:$control/code/scripts:$solar/project/src:$solar/project/scripts"
export HF_HOME="$solar/hf-cache"
python="$solar/.venv-x86/bin/python"
train="$solar/project/data/9_16_train_set/train"
groups="$solar/project/data/supplement/SolarDefectDataset_supplement/train_groups.csv"
test_images="$solar/project/data/9_30_test_set/test/IR/image"
v70="$solar/v44/v70_v60_testbg_cracks085.json"
clusters="$solar/diag_phase1/clusters/test_clusters.json"
reason="$solar/runs/codex_ir_consistency_20261201a/final_restore_check/test"
if [[ "$arm" == cxl ]]; then
    model=convnext
    spec=convnext_large.fb_in22k_ft_in1k
    rev=dc2e53fad264aa1fb4e5940e0d1c9b79ac6e0854
    batch=12
elif [[ "$arm" == dino ]]; then
    model=dino
    spec=vit_large_patch14_dinov2.lvd142m
    rev=4741e1cafbf45415e77074bb0cb42dba76c8684a
    batch=8
else
    echo "Unknown arm $arm" >&2; exit 2
fi
weights="$HF_HOME/hub/models--timm--$spec/snapshots/$rev/model.safetensors"
fold="$solar/runs/ir_folds_base_20261124/base_$site/validation_raw.json"
prefix="${site,,}_${arm}_s0"
all="all_${arm}_s0"
scorer=( "$python" -u code/scripts/score_ir_context.py )
train_args=( --train-root "$train" --groups "$groups" --backbone "$model" --weights "$weights" --seed 0
             --size 224 --batch "$batch" --workers 4 --epochs 4 --normals-per-epoch 1800 )

case "$stage" in
    oof)
        [[ -f "$prefix.oof.json" ]] || "${scorer[@]}" score --base "$fold" --checkpoint "$prefix/last.pt" \
            --held-out "$site" --groups "$groups" --images "$train/IR/image" --expand-px .5 --out "$prefix.oof.json"
        "${scorer[@]}" audit --scores "$prefix.oof.json" --base "$fold" --train-root "$train" --groups "$groups" \
            --held-out "$site" --reference "$solar/runs/codex_ir_detected_20261201a/$site.json" \
            --members tiny0 small0 --out "$prefix.geometry.json"
        ;;
    palette)
        legacy="$solar/runs/pseudo_tracks_20261128"
        "$python" -u code/scripts/audit_ir_palette_route.py --site "$site" --raw "$fold" --groups "$groups" \
            --train-root "$train" --context "$prefix/last.pt" --legacy "$legacy/fix1/mmd_w0.01_pseudo/$site/IR_last.pt" \
            "$legacy/small/mmd_pseudo/$site/IR_last.pt" --out "$prefix.route.json"
        ;;
    paired)
        plain="${prefix}_oof.json"
        if [[ ! -f "$plain" ]]; then
            plain="$prefix.oof.json"
        fi
        [[ -f "$plain" ]] || "${scorer[@]}" score --base "$fold" --checkpoint "$prefix/last.pt" --held-out "$site" \
            --groups "$groups" --images "$train/IR/image" --expand-px .5 --batch 16 --out "$plain"
        adapted="$prefix.tent.json"
        [[ -f "$adapted" ]] || "${scorer[@]}" score --base "$fold" --checkpoint "$prefix/last.pt" --held-out "$site" \
            --groups "$groups" --images "$train/IR/image" --expand-px .5 --batch 8 --tent-lr .00001 --out "$adapted"
        "$python" -u code/scripts/compare_ir_context_tent.py --site "$site" --raw "$fold" \
            --views "$solar/runs/codex_ir_consistency_20261201a/$site.json" --plain "$plain" --tent "$adapted" \
            --groups "$groups" --train-root "$train" --out "$prefix.paired.json"
        ;;
    all)
        "$python" -u code/src/train_cls_v2.py "${train_args[@]}" --all --out "$all"
        ;;
    selftrain)
        "$python" -u code/src/train_cls_v2.py "${train_args[@]}" --all --pseudo-base "$v70" \
            --pseudo-images "$test_images" --pseudo-pairs "$solar/v44/pairs_test.json" \
            --teacher-scores "$all.test.json" --pseudo-per-class 240 --mmd-weight .01 --out "${all}_self"
        ;;
    test|test-self|tent)
        [[ "$stage" != test-self ]] || all="${all}_self"
        extra=()
        suffix=test
        if [[ "$stage" == tent ]]; then
            extra=( --tent-lr .00001 )
            suffix=tent
        fi
        "${scorer[@]}" score --checkpoint "$all/last.pt" --base "$v70" --images "$test_images" \
            --batch "$((batch * 2))" --sites "$clusters" "${extra[@]}" --out "$all.$suffix.json"
        ;;
    candidate|candidate-self)
        [[ "$stage" != candidate-self ]] || all="${all}_self"
        "${scorer[@]}" apply --base "$v70" --scores "$solar/v44/v60_v53_round3_mmd_ens.scores.json" "$all.test.json" \
            --images "$test_images" --sites "$clusters" --matrix "$reason/reason_matrix.json" \
            --reason-eo "$reason/v22_newdet.json" --mix rank --cut quota --palette-route --out "$all.ir.json"
        ;;
    *) echo "Unknown stage $stage" >&2; exit 2 ;;
esac
