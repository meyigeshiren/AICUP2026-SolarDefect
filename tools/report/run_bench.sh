#!/usr/bin/env bash
# Wait until the GPU has had no compute process for 180 s, then time every inference stage once.
# CPU is limited to cores 0-7 (half of the 16 logical CPUs) and runs at low priority.
# Used for the timings in README 7 and report section 1-4; see tools/report/bench_inference.py.
# Each run writes to its own bench_out/<time> and bench_work/<time> folders.
set -euo pipefail
B=${BENCH_ROOT:-$HOME/aicup_bench}  # folder with data/, official/, release/, .venv and this repo
R=$B/AICUP2026-SolarDefect
RUN=$(date +%Y%m%d_%H%M%S)
OUT=$B/bench_out/$RUN
WORK=$B/bench_work/$RUN
mkdir -p "$B/bench_out" "$B/bench_work"
mkdir "$OUT" "$WORK"  # fails instead of overwriting an earlier run
LOGGER=
finish() {  # always leaves end.txt, whatever step the run stopped at
  status=$?
  if [ -z "$LOGGER" ]; then
    logger=not_started
  elif kill -0 "$LOGGER" 2>/dev/null; then
    logger=running_until_end
    kill "$LOGGER" 2>/dev/null || true
  else
    logger=STOPPED_EARLY  # gpu_apps.csv does not cover the whole run
  fi
  { date -Is; echo "exit_status=$status"; echo "gpu_logger=$logger"; } > "$OUT/end.txt"
  nvidia-smi > "$OUT/nvidia_smi_after.txt" 2>&1 || true
}
trap finish EXIT
uptime_s() { cut -d. -f1 /proc/uptime; }  # monotonic, unaffected by clock changes
echo "run $RUN: waiting for 180 s without other GPU processes"
# Checked every 30 s; a busy GPU or a failed nvidia-smi query restarts the 180 s wait.
# A process that appears and ends between two checks is not seen here; gpu_apps.csv logs the run itself.
idle_since=
while :; do
  if apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader) && [ -z "$apps" ]; then
    idle_since=${idle_since:-$(uptime_s)}
    if [ $(( $(uptime_s) - idle_since )) -ge 180 ]; then
      break
    fi
  else
    idle_since=
  fi
  sleep 30
done
date -Is > "$OUT/start.txt"
nvidia-smi > "$OUT/nvidia_smi_before.txt"
# log every GPU process during the run, to show whether anyone else used the GPU meanwhile
nvidia-smi --query-compute-apps=timestamp,pid,process_name,used_memory --format=csv -l 5 > "$OUT/gpu_apps.csv" &
LOGGER=$!
cd "$R"
OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 nice -n 10 taskset -c 0-7 \
  "$B/.venv/bin/python" -u tools/report/bench_inference.py \
  --test-root "$B/data/9_30_test_set" --train-root "$B/data/9_16_train_set" \
  --release "$B/release/weights" --submission "$B/release/submission_final.json" \
  --official "$B/official" --workdir "$WORK" --out "$OUT/bench.json" 2>&1 | tee "$OUT/bench.log"
