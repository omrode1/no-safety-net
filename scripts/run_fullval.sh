#!/usr/bin/env bash
# Part C: full val2017 (5000 images) headline runs (overnight 2026-11-29).
# Per setting: Phase 2 --split full (FP32 ref + INT8 MinMax-512 x 3 seeds, emulated, no FP16) then the streamed Phase 3
# (src/phase3_stream.py: same metrics as phase3.py, verified identical on the 500-image subset: 462/462 numbers equal).
# Order: YOLOv10n, YOLO26n, then YOLO26n with the one-to-one class branch kept FP32 (the fix, if time allows).
# Usage: bash scripts/run_fullval.sh [log_file]
set -u
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python
LOG=${1:-fullval.log}
run() {  # label model extra-args...
  local label=$1 model=$2; shift 2
  echo "=== $(date +%H:%M:%S) $label: phase2 full" | tee -a "$LOG"
  local out; out=$(mktemp)
  if $PY -m src.phase2 --weights "$model" --split full --exec emu --no-fp16 "$@" 2>&1 | tee -a "$LOG" >"$out" \
      && [ "${PIPESTATUS[0]}" -eq 0 ]; then
    local src; src=$(grep -a "^run dir:" "$out" | head -1 | sed 's/^run dir: //' | tr -d '[:cntrl:]')
    echo "=== $(date +%H:%M:%S) $label: phase3 (streamed) on $src" | tee -a "$LOG"
    $PY -m src.phase3_stream --source "$src" >>"$LOG" 2>&1 || echo "!!! phase3_stream failed $label" | tee -a "$LOG"
  else
    echo "!!! phase2 stopped $label" | tee -a "$LOG"
  fi
  rm -f "$out"
}
run "YOLOv10n" yolov10n.pt
run "YOLO26n" yolo26n.pt
run "YOLO26n o2o-cls-FP32" yolo26n.pt --keep-float '^/one2one_cv3[.]' --kf-tag o2ocls
echo "=== $(date +%H:%M:%S) full-val done" | tee -a "$LOG"
