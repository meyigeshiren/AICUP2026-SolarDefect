#!/usr/bin/env bash
# Serial lab refits, with persistent artifacts and transient optimizer checkpoints in RAM.
set -euo pipefail

lab=${SOLAR_LAB_ROOT:-"$HOME/SolarDefect"}
inputs="$lab/runs/sprint_20261202/panels"
run=${PANEL_FULL_RUN:-"$lab/runs/sprint_20261203/panels"}
scratch=${PANEL_FULL_SCRATCH:-"/dev/shm/solardefect_panels_20261203_$(id -u)"}
lock=${SOLAR_GPU_LOCK:-"$lab/runs/sprint_20261202/control/queue/pilots.lock"}
py="$lab/.venv-x86/bin/python"
script="$inputs/code/scripts/panel_selftrain.py"

train_mod() (
    set -euo pipefail
    local mod="$1" size="$2" batch="$3"
    local dest="$run/$mod" tmp="$scratch/$mod"
    if [[ -e "$dest" || -e "$tmp" ]]; then
        echo "Existing cycle for $mod; choose a fresh run/scratch path." >&2
        return 2
    fi
    mkdir -p "$dest" "$scratch"
    exec 9>>"$lock"
    flock 9
    while [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]]; do
        sleep 15
    done
    exec > >(tee "$dest/run.log") 2>&1
    local seed=0 epochs=8
    local args=(train --dataset "$inputs/${mod}_all" --weights "$inputs/weights/yolo11x-seg.pt"
                --imgsz "$size" --batch "$batch" --epochs "$epochs" --seed "$seed" --out "$tmp")
    printf '%q ' "$py" "$script" "${args[@]}" > "$dest/command.sh"
    printf '\n' >> "$dest/command.sh"
    date --iso-8601=seconds > "$dest/started"
    "$py" -u "$script" "${args[@]}"
    mkdir "$dest/weights"
    cp "$tmp/recipe.json" "$dest/"
    cp "$tmp/student/results.csv" "$tmp/student/args.yaml" "$dest/"
    cp "$tmp/student/weights/last.pt" "$dest/weights/last.partial"
    mv "$dest/weights/last.partial" "$dest/weights/last.pt"
    (
        cd "$dest"
        sha256sum weights/last.pt command.sh recipe.json results.csv args.yaml > SHA256SUMS.txt
        sha256sum -c SHA256SUMS.txt
    )
    date --iso-8601=seconds > "$dest/completed"
)

mkdir -p "$run"
case "${1:-both}" in
    ir) train_mod ir 960 2 ;;
    eo) train_mod eo 1280 1 ;;
    both)
        # Keep the two runs independent if one fails.
        set +e
        train_mod ir 960 2
        ir_status=$?
        train_mod eo 1280 1
        eo_status=$?
        printf 'ir=%s\neo=%s\n' "$ir_status" "$eo_status" > "$run/status"
        exit "$((ir_status || eo_status))"
        ;;
    *) echo "Usage: $0 [ir|eo|both]" >&2; exit 2 ;;
esac
