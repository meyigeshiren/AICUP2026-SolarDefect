#!/usr/bin/env bash
# Run one staged anchor set after the serialized full refits.
set -euo pipefail
lab=${SOLAR_LAB_ROOT:-"$HOME/SolarDefect"}
work="$lab/runs/sprint_20261203/geometry"
refits="$lab/runs/sprint_20261203/panels"
tools="$lab/runs/sprint_20261202/panels/code/scripts"
py="$lab/.venv-x86/bin/python"
cd "$work"
case "${1:?IR or EO required}" in
    IR) mod=IR; name=ir; anchors=ir_palette.json; size=960; color=gray; expand=0.5
        teacher="$lab/runs/ir_detector_l960_20261118/all/training/IR/weights/last.pt" ;;
    EO) mod=EO; name=eo; anchors=eo_original.json; size=1280; color=raw; expand=0
        teacher="$lab/runs/20261104_022045_scale_detector/training/EO/weights/last.pt" ;;
    *) exit 2 ;;
esac
exec 9>>"$lab/runs/sprint_20261202/control/queue/pilots.lock"
flock 9
while [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]]; do sleep 10; done
test -f "$refits/$name/completed"
(cd "$refits/$name" && sha256sum -c SHA256SUMS.txt)
date --iso-8601=seconds
output="$name"
if [[ "$mod" == EO ]]; then output="eo_original"; fi
"$py" -u "$tools/panel_mask_fusion.py" --mod "$mod" --images "$lab/project/data/9_30_test_set/test/$mod/image" \
    --base "$anchors" --source "$refits/$name/weights/last.pt" "$size" orig raw 1 \
    --source "$teacher" "$size" h "$color" 1 --labels solar_panel --expand "$expand" --out "${output}_refined.json"
"$py" -u panel_geometry_delta.py audit --input "$anchors" --refined "${output}_refined.json" --out "${output}_delta.json"
date --iso-8601=seconds > "${output}_completed"
