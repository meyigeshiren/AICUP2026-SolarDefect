#!/usr/bin/env bash
# Run the preselected one-seed experiments serially on the lab RTX 5080.
set -euo pipefail
lab_root=${SOLAR_LAB_ROOT:-"$HOME/SolarDefect"}
control="$lab_root/runs/sprint_20261202/control"
panels="$lab_root/runs/sprint_20261202/panels"
eo="$lab_root/runs/eo_native_sprint_1202"
py="$lab_root/.venv-x86/bin/python"
train="$lab_root/project/data/9_16_train_set/train"
groups="$lab_root/project/data/supplement/SolarDefectDataset_supplement/train_groups.csv"
export PYTHONPATH="$lab_root/project/src:$lab_root/project/scripts"
export HF_HOME="$lab_root/hf-cache" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
cn="$HF_HOME/hub/models--timm--convnext_large.fb_in22k_ft_in1k/snapshots/dc2e53fad264aa1fb4e5940e0d1c9b79ac6e0854/model.safetensors"
dino="$HF_HOME/hub/models--timm--vit_large_patch14_dinov2.lvd142m/snapshots/4741e1cafbf45415e77074bb0cb42dba76c8684a/model.safetensors"
if [[ ${1:-} == series ]]; then
    shift
    failed=0
    for job in "$@"; do
        bash "$0" "$job" || failed=1
    done
    exit "$failed"
fi
cd "$control"
mkdir -p queue
exec 9>queue/pilots.lock
flock 9

run_pilot() {
    local name=$1
    shift
    if [[ -f "queue/$name.done" ]]; then return; fi
    if [[ -f "queue/$name.log" ]]; then
        echo "Inspect the previous $name run before retrying" >&2
        return 1
    fi
    # Also yield to other legitimate users of the shared card between pilots.
    while [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)" ]]; do sleep 5; done
    date -Is
    printf 'Starting %s' "$name"; printf ' %q' "$@"; printf '\n'
    printf '%q ' "$@" >"queue/$name.command"
    if "$@" >"queue/$name.log" 2>&1; then
        date -Is >"queue/$name.done"
    else
        local status=$?
        tail -n 12 "queue/$name.log" >&2
        printf '%s %s\n' "$(date -Is)" "$status" >"queue/$name.failed"
        return "$status"
    fi
}

ir_job() {
    local site=$1 model=$2 weights=$3 batch=$4 job=$5
    run_pilot "$job" "$py" -u code/src/train_cls_v2.py --train-root "$train" --groups "$groups" \
        --holdout "$site" --backbone "$model" --weights "$weights" --seed 0 --size 224 --batch "$batch" \
        --workers 4 --epochs 4 --normals-per-epoch 1800 --stress ironbow jet inferno hot plasma turbo --out "$job"
}

actual_ir() {
    local site=$1 job=$2
    local raw="$lab_root/runs/ir_folds_base_20261124/base_${site}/validation_raw.json"
    run_pilot "${job}_score" "$py" -u code/scripts/score_ir_context.py score --base "$raw" \
        --checkpoint "$job/last.pt" --held-out "$site" --groups "$groups" --images "$train/IR/image" \
        --expand-px 0.5 --out "${job}_oof.json" || return 1
    run_pilot "${job}_geometry" "$py" -u code/scripts/score_ir_context.py audit --scores "${job}_oof.json" \
        --base "$raw" --train-root "$train" --groups "$groups" --held-out "$site" \
        --reference "$lab_root/runs/codex_ir_detected_20261201a/$site.json" --members tiny0 small0 \
        --out "${job}_geometry.json"
}

case "${1:-}" in
    ir-dino-g04) ir_job G04 dino "$dino" 8 g04_dino_s0 ;;
    ir-dino-g02|ir-dino-g03)
        site=${1#ir-dino-}
        job="${site}_dino_s0"
        ir_job "${site^^}" dino "$dino" 8 "$job"
        actual_ir "${site^^}" "$job" ;;
    ir-dino-verify)
        legacy="$lab_root/runs/codex_ir_consistency_20261201a"
        prior="$lab_root/runs/codex_ir_detected_20261201a"
        run_pilot ir_dino_verify_four_sites env PYTHONPATH="$legacy/probe:$prior/probe/scripts:$control/code/src:$PYTHONPATH" \
            "$py" -u code/scripts/eval_ir_dino_verifier.py --scores "$legacy" --runs "$lab_root/runs" \
            --prior "$prior" --pairs "$lab_root/v44/pairs_train.json" --dino "$control" --baseline "$legacy/consistency.json" \
            --train-root "$train" --groups "$groups" --out "$control/ir_dino_verifier_four_sites.json" ;;
    ir-external-palette)
        run_pilot ir_real_palette_ranking "$py" -u code/scripts/eval_real_ir_palette.py \
            --data "$lab_root/external/marcos_thermography" --legacy "$lab_root/runs/pseudo_tracks_20261128/round3" \
            --raptor "$lab_root/runs/ir_external_v11_20261115/training" --views "$lab_root/runs/codex_ir_consistency_20261201a/test/views.json" \
            --out "$control/ir_real_palette_ranking.json" ;;
    ir-raptor-test-scores)
        raptor="$lab_root/runs/ir_external_v11_20261115/training"
        run_pilot ir_raptor_test_scores "$py" -u code/scripts/score_ir_detector_crops.py \
            --raw "$lab_root/v44/v70_v60_testbg_cracks085.json" --images "$lab_root/project/data/9_30_test_set/test/IR/image" \
            --model raptor0 "$raptor/seed0/IR_all.pt" --model raptor1 "$raptor/seed1/IR_all.pt" \
            --model raptor2 "$raptor/seed2/IR_all.pt" --save-views --out "$control/ir_raptor_test_scores.json" ;;
    ir-raptor-archive-g01|ir-raptor-archive-g03)
        site=${1##*-}
        dev="$lab_root/runs/ir_external_dev_20261115/training/absolute+external"
        run_pilot "${site}_raptor_archived_rank" env PYTHONPATH="$control/code/src:$control/code/scripts:$PYTHONPATH" \
            "$py" -u code/scripts/eval_ir_expert_holdout.py --site "${site^^}" --groups "$groups" --train-root "$train" \
            --raw "$lab_root/runs/ir_folds_base_20261124/base_${site^^}/validation_raw.json" \
            --legacy "$lab_root/runs/codex_ir_consistency_20261201a/${site^^}.json" --expert-val-groups G01 G03 G09 G12 \
            --expert "$dev/seed0/IR_last.pt" "$dev/seed1/IR_last.pt" "$dev/seed2/IR_last.pt" --out "$control/${site}_raptor_archived_rank.json" ;;
    ir-raptor-tmpfs-g02|ir-raptor-tmpfs-g04)
        site=${1##*-}
        run_pilot "${site}_raptor_tmpfs" env PYTHONPATH="$control/code/src:$control/code/scripts:$PYTHONPATH" \
            "$py" -u code/scripts/eval_ir_expert_tmpfs.py --lab-root "$lab_root" --site "${site^^}" \
            --out "$control/${site}_raptor_tmpfs_rank.json" ;;
    ir-batch-g01-1|ir-batch-g01-4|ir-batch-g04-1|ir-batch-g04-4|ir-mask-g01-1|ir-mask-g04-1)
        config=${1#ir-*-}
        site=${config%-*}
        accumulation=${config##*-}
        job="${site}_dino_inherited_a${accumulation}"
        trainer=batch_probe/src/train_cls_v2.py
        extra=()
        if [[ $1 == ir-mask-* ]]; then
            trainer=mask_probe/src/train_cls_v2.py
            extra=(--train-mask-projection)
            job="${job}_learn_mask"
        fi
        run_pilot "$job" env PYTHONPATH="$control/code/src:$control/code/scripts:$PYTHONPATH" \
            "$py" -u "$trainer" --train-root "$train" --groups "$groups" --holdout "${site^^}" \
            --backbone dino --size 224 --weights "$dino" --init-checkpoint "${site}_dino_s0/last.pt" \
            --seed 0 --batch 8 --accum-steps "$accumulation" --epochs 2 --lr .00003 --workers 4 --normals-per-epoch 1800 \
            --skip-crop-evaluation "${extra[@]}" --out "$job"
        actual_ir "${site^^}" "$job" ;;
    ir-cn-g01) ir_job G01 convnext "$cn" 12 g01_cxl_s0 ;;
    ir-dino-g01) ir_job G01 dino "$dino" 8 g01_dino_s0 ;;
    ir-g01-palette) run_pilot ir_g01_cxl_palette bash code/scripts/run_ir_context_sprint.sh palette cxl G01 ;;
    ir-all|ir-test|ir-candidate|ir-selftrain|ir-test-self|ir-candidate-self|ir-tent)
        stage=${1#ir-}
        run_pilot "ir_refit_$stage" bash code/scripts/run_ir_context_sprint.sh "$stage" cxl G04 ;;
    ir-g01-dino-geometry) actual_ir G01 g01_dino_s0 ;;
    ir-tent-holdout)
        raw="$lab_root/runs/ir_folds_base_20261124/base_G04/validation_raw.json"
        run_pilot ir_tent_g04_score "$py" -u code/scripts/score_ir_context.py score --base "$raw" \
            --checkpoint g04_cxl_s0/last.pt --held-out G04 --groups "$groups" --images "$train/IR/image" \
            --expand-px 0.5 --tent-lr .00001 --out g04_cxl_tent_oof.json
        run_pilot ir_tent_g04_audit "$py" -u code/scripts/score_ir_context.py audit --base "$raw" \
            --scores g04_cxl_tent_oof.json --train-root "$train" --groups "$groups" --held-out G04 \
            --reference "$lab_root/runs/codex_ir_detected_20261201a/G04.json" --members tiny0 small0 --out g04_cxl_tent_comparison.json ;;
    eo-dino-geometry)
        run_pilot eo_g01_dino_detector "$py" -u "$eo/code/scripts/train_eo_native.py" score \
            --predictions "$eo/g01_detector.json" --images "$train/EO/image" --weights "$dino" \
            --checkpoint "$eo/dino_g01/EO_last_delta.pt" --backbone dinov2 --batch 6 --out "$eo/dino_g01_detector" ;;
    eo-panel-compare)
        teacher="$lab_root/runs/20261104_022045_scale_detector"
        common=(--mod EO --images "$train/EO/image" --base "$teacher/validation_predictions.json" --gt "$panels/eo_g03/val_gt.json")
        run_pilot eo_teacher_masks_g03 "$py" -u "$panels/code/scripts/panel_mask_fusion.py" "${common[@]}" \
            --source "$teacher/training/EO/weights/last.pt" 1280 orig raw 1 --source "$teacher/training/EO/weights/last.pt" 1280 h raw 1 \
            --out "$panels/eo_g03_teacher_fused.json"
        run_pilot eo_student_masks_g03_ep3 "$py" -u "$panels/code/scripts/panel_mask_fusion.py" "${common[@]}" \
            --source "$panels/eo_g03_x1280_s0/student/weights/last.pt" 1280 orig raw 1 \
            --source "$teacher/training/EO/weights/last.pt" 1280 h raw 1 --out "$panels/eo_g03_epoch3_fused.json" ;;
    eo-nov4-last)
        run_pilot eo_nov4_last_g01_g03 "$py" -u "$eo/code/scripts/eo_archived_detector.py" \
            --lab "$lab_root" --weights last --sites G01 G03 --out "$eo/nov4_last_g01_g03.json" ;;
    eo-v25-g03)
        run_pilot eo_g03_v25_raw "$py" -u "$lab_root/project/scripts/lab_eo_test_raw.py" \
            --weights "$lab_root/runs/eo_detector_l1280_20261119/all/training/EO/weights/best.pt" \
            --test-root "$lab_root/v44/prb_insample" --keys-from "$panels/eo_g03/val_gt.json" --imgsz 1280 \
            --out "$panels/eo_g03_v25_raw.json" ;;
    eo-panel-test)
        teacher="$lab_root/runs/20261104_022045_scale_detector/training/EO/weights/last.pt"
        run_pilot eo_v70_normal_tta "$py" -u "$panels/code/scripts/panel_mask_fusion.py" --mod EO \
            --images "$lab_root/project/data/9_30_test_set/test/EO/image" --base "$lab_root/v44/v70_v60_testbg_cracks085.json" \
            --source "$teacher" 1280 orig raw 1 --source "$teacher" 1280 h raw 1 \
            --labels solar_panel --out "$panels/eo_v70_normal_tta.json" ;;
    eo-half-test)
        teacher="$lab_root/runs/20261104_022045_scale_detector/training/EO/weights/last.pt"
        input="$lab_root/v44/v70_v60_testbg_cracks085.json"
        images="$lab_root/project/data/9_30_test_set/test/EO/image"
        run_pilot eo_test_all_label_tta "$py" -u "$panels/code/scripts/panel_mask_fusion.py" --mod EO \
            --images "$images" --base "$input" --source "$teacher" 1280 orig raw 1 --source "$teacher" 1280 h raw 1 \
            --labels solar_panel crack --out "$panels/eo_v70_all_label_tta.json"
        run_pilot eo_test_half_geometry "$py" -u code/scripts/select_eo_edge_geometry.py --base "$input" \
            --tta "$panels/eo_v70_all_label_tta.json" --images "$images" --mode half --out "$panels/eo_v70_half_geometry.json" ;;
    eo-panel-v70-g03)
        teacher="$lab_root/runs/20261104_022045_scale_detector/training/EO/weights/last.pt"
        run_pilot eo_v70_normal_tta_g03 "$py" -u "$panels/code/scripts/panel_mask_fusion.py" --mod EO \
            --images "$train/EO/image" --base "$panels/eo_g03_incumbent.json" --gt "$panels/eo_g03/val_gt.json" \
            --source "$teacher" 1280 orig raw 1 --source "$teacher" 1280 h raw 1 \
            --labels solar_panel --out "$panels/eo_g03_incumbent_tta.json" ;;
    eo-panel-student-g03)
        teacher="$lab_root/runs/20261104_022045_scale_detector/training/EO/weights/last.pt"
        student="$panels/eo_g03_x1280_s0_b1resume/student/weights/last.pt"
        run_pilot eo_g03_incumbent_student_ep8 "$py" -u "$panels/code/scripts/panel_mask_fusion.py" --mod EO \
            --images "$train/EO/image" --base "$panels/eo_g03_incumbent.json" --gt "$panels/eo_g03/val_gt.json" \
            --source "$student" 1280 orig raw 1 --source "$teacher" 1280 h raw 1 \
            --labels solar_panel --out "$panels/eo_g03_incumbent_student_ep8.json" ;;
    eo-panel-four-sites)
        teacher="$lab_root/runs/20261104_022045_scale_detector"
        prefix="$panels/eo_mask_four_sites"
        run_pilot eo_mask_four_truth "$py" -u code/scripts/eval_eo_mask_sites.py prepare \
            --groups "$groups" --split "$teacher/split_manifest.json" --train-root "$train" --out "$prefix.gt.json"
        run_pilot eo_mask_four_v25 "$py" -u "$lab_root/project/scripts/lab_eo_test_raw.py" \
            --weights "$lab_root/runs/eo_detector_l1280_20261119/all/training/EO/weights/best.pt" \
            --test-root "$lab_root/v44/prb_insample" --keys-from "$prefix.gt.json" --imgsz 1280 --out "$prefix.raw.json"
        run_pilot eo_mask_four_corners "$py" -u "$panels/code/scripts/replay_eo_panel_incumbent.py" --report "$prefix.corners-source.json" \
            corners --prb "$lab_root/v44/prb_insample/pred.json" --raw "$prefix.raw.json" --gt "$prefix.gt.json" --out "$prefix.base.json"
        weights="$teacher/training/EO/weights/last.pt"
        run_pilot eo_mask_four_tta "$py" -u "$panels/code/scripts/panel_mask_fusion.py" --mod EO \
            --images "$train/EO/image" --base "$prefix.base.json" --source "$weights" 1280 orig raw 1 --source "$weights" 1280 h raw 1 \
            --labels solar_panel crack --out "$prefix.tta.json"
        run_pilot eo_mask_four_score "$py" -u code/scripts/eval_eo_mask_sites.py compare --groups "$groups" \
            --gt "$prefix.gt.json" --base "$prefix.base.json" --refined "$prefix.tta.json" --out "$prefix.report.json" ;;
    ir-paired-g01|ir-paired-g04)
        site=${1#ir-paired-}
        run_pilot "${site}_five_paired" bash code/scripts/run_ir_context_sprint.sh paired cxl "${site^^}" ;;
    ir-g04-palette-verify)
        legacy="$lab_root/runs/pseudo_tracks_20261128"
        run_pilot ir_g04_palette_verify env PYTHONPATH="$control/code/src:$control/code/scripts:$PYTHONPATH" \
            "$py" -u code/scripts/audit_ir_palette_route.py --site G04 \
            --raw "$lab_root/runs/ir_folds_base_20261124/base_G04/validation_raw.json" --groups "$groups" \
            --train-root "$train" --context g04_cxl_s0/last.pt \
            --legacy "$legacy/fix1/mmd_w0.01_pseudo/G04/IR_last.pt" "$legacy/small/mmd_pseudo/G04/IR_last.pt" \
            --out g04_cxl_s0.route_verified.json ;;
    eo-memo)
        run_pilot eo_cn_memo_g01 "$py" -u "$eo/code/scripts/train_eo_native.py" score --memo --memo-lr .001 \
            --predictions "$eo/g01_detector.json" --images "$train/EO/image" --weights "$cn" \
            --checkpoint "$eo/cn_g01/EO_last_delta.pt" --batch 12 --out "$eo/cn_g01_detector_memo" ;;
    eo-panel-resume)
        run_pilot eo_g03_resume "$py" -u "$panels/code/scripts/panel_selftrain.py" train --resume --dataset "$panels/eo_g03" \
            --weights "$panels/eo_g03_x1280_s0/student/weights/last.pt" --out "$panels/eo_g03_x1280_s0_b1resume" \
            --imgsz 1280 --batch 1 --epochs 8 --seed 0 ;;
    eo-all|eo-selftrain|eo-cn-all|eo-cn-selftrain)
        extra=()
        arm=dino
        backbone=dinov2
        init=$dino
        batch=4
        if [[ "$1" == eo-cn-* ]]; then arm=cn; backbone=convnext; init=$cn; batch=8; fi
        out="all_${arm}_s0"
        if [[ $1 == *selftrain ]]; then
            out="all_${arm}_self_s0"
            extra=(--pseudo "$eo/all_${arm}_pseudo.json" --images "$lab_root/project/data/9_30_test_set/test/EO/image")
        fi
        run_pilot "$out" "$py" -u "$eo/code/scripts/train_eo_native.py" train --train-root "$train" --groups "$groups" \
            --weights "$init" --holdout ALL --backbone "$backbone" --batch "$batch" --seed 0 --epochs 3 --normals 1200 \
            --per-cause 192 --blend poisson "${extra[@]}" --out "$eo/$out" ;;
    eo-test|eo-test-self|eo-cn-test|eo-cn-test-self)
        arm=all_dino_s0
        backbone=dinov2
        init=$dino
        if [[ "$1" == eo-cn-* ]]; then arm=all_cn_s0; backbone=convnext; init=$cn; fi
        if [[ $1 == *-self ]]; then arm="${arm%_s0}_self_s0"; fi
        run_pilot "test_$arm" "$py" -u "$eo/code/scripts/train_eo_native.py" score --backbone "$backbone" --weights "$init" \
            --predictions "$lab_root/v44/v70_v60_testbg_cracks085.json" --images "$lab_root/project/data/9_30_test_set/test/EO/image" \
            --checkpoint "$eo/$arm/EO_last_delta.pt" --batch 8 --out "$eo/${arm}_test" ;;
    eo-pseudo|eo-cn-pseudo)
        arm=dino
        if [[ "$1" == eo-cn-pseudo ]]; then arm=cn; fi
        run_pilot "eo_${arm}_multiview_pseudo" "$py" -u "$eo/code/scripts/eo_view_probe.py" pseudo --base "$lab_root/v44/v70_v60_testbg_cracks085.json" \
            --pairs "$lab_root/v44/pairs_test_eo.json" --scores "$eo/all_${arm}_s0_test/scores.json" --out "$eo/all_${arm}_pseudo.json" ;;
    eo-cn-candidate|eo-cn-candidate-self)
        arm=all_cn_s0
        if [[ $1 == *-self ]]; then arm=all_cn_self_s0; fi
        run_pilot "candidate_${arm}" "$py" -u "$eo/code/scripts/eo_view_probe.py" apply \
            --base "$lab_root/v44/v70_v60_testbg_cracks085.json" --scores "$eo/${arm}_test/scores.json" \
            --pairs "$lab_root/v44/pairs_test_eo.json" --proposals "$lab_root/runs/eo_union_20261123/test_raw_nov4.json" \
            --proposal-floor .70 --threshold .80 --matrix "$lab_root/project/work/reason_matrix.json" --out "$eo/${arm}_nov4.json" ;;
    panel-ir|panel-eo)
        mod=${1#panel-}
        size=960
        if [[ "$mod" == eo ]]; then size=1280; fi
        if [[ "$mod" == ir ]]; then
            actual_ir G04 g04_cxl_s0 || echo "Inspect G04 ConvNeXt true-geometry log"
            actual_ir G04 g04_dino_s0 || echo "Inspect G04 DINOv2 true-geometry log"
            actual_ir G01 g01_cxl_s0 || echo "Inspect G01 ConvNeXt true-geometry log"
            run_pilot eo_g01_cn_detector "$py" -u "$eo/code/scripts/train_eo_native.py" score \
                --predictions "$eo/g01_detector.json" --images "$train/EO/image" --weights "$cn" \
                --checkpoint "$eo/cn_g01/EO_last_delta.pt" --batch 12 --out "$eo/cn_g01_detector" || echo "Inspect EO score log"
            teacher="$lab_root/runs/ir_detector_l960_20261118/dev"
            run_pilot ir_sam_g03 "$py" -u "$eo/code/scripts/eo_sam_probe.py" --weights "$eo/sam2.1_t.pt" \
                --train "$train" --groups "$groups" --detector "$lab_root/runs/ir_folds_base_20261124/base_G03/validation_raw.json" \
                --mod IR --site G03 --out "$eo/sam_g03.json" || echo "Inspect SAM log"
            run_pilot ir_teacher_masks_g03 "$py" -u "$panels/code/scripts/panel_mask_fusion.py" --mod IR \
                --images "$train/IR/image" --base "$teacher/validation_raw.json" --gt "$panels/ir_g03/val_gt.json" \
                --source "$teacher/training/IR/weights/last.pt" 960 orig gray 1 \
                --source "$teacher/training/IR/weights/last.pt" 960 h gray 1 --expand 0.5 \
                --out "$panels/ir_g03_teacher_fused.json" || echo "Inspect teacher mask log"
        fi
        job="${mod}_g03_x${size}_s0"
        run_pilot "$job" "$py" -u "$panels/code/scripts/panel_selftrain.py" train \
            --dataset "$panels/${mod}_g03" --weights "$panels/weights/yolo11x-seg.pt" \
            --out "$panels/$job" --imgsz "$size" --batch 2 --epochs 8 --seed 0
        if [[ "$mod" == ir ]]; then
            run_pilot ir_student_masks_g03 "$py" -u "$panels/code/scripts/panel_mask_fusion.py" --mod IR \
                --images "$train/IR/image" --base "$teacher/validation_raw.json" --gt "$panels/ir_g03/val_gt.json" \
                --source "$panels/$job/student/weights/last.pt" 960 orig raw 1 \
                --source "$teacher/training/IR/weights/last.pt" 960 h gray 1 --expand 0.5 --out "$panels/ir_g03_fused.json"
        fi ;;
    eo-dino-g01)
        run_pilot eo_g01_dino_s0 "$py" -u "$eo/code/scripts/train_eo_native.py" train \
            --train-root "$train" --groups "$groups" --weights "$dino" --backbone dinov2 --holdout G01 \
            --seed 0 --epochs 3 --batch 4 --normals 1200 --per-cause 192 --blend poisson --out "$eo/dino_g01" ;;
    eo-cn-g04|eo-dino-g04)
        arm=cn; backbone=convnext; init=$cn; batch=8
        if [[ $1 == eo-dino-g04 ]]; then arm=dino; backbone=dinov2; init=$dino; batch=4; fi
        run_pilot "eo_${arm}_g04_s0" "$py" -u "$eo/code/scripts/train_eo_native.py" train \
            --train-root "$train" --groups "$groups" --holdout G04 --weights "$init" --backbone "$backbone" \
            --seed 0 --epochs 3 --batch "$batch" --normals 1200 --per-cause 192 --blend poisson --out "$eo/${arm}_g04" ;;
    *) echo "Select ir-dino-g04, ir-cn-g01, ir-dino-g01, panel-ir, panel-eo or eo-dino-g01" >&2; exit 2 ;;
esac
