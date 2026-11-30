#!/usr/bin/env bash
# Full val2017 (5000 images) for the s-size models, same recipe as scripts/run_fullval.sh (nano).
# Why: the s-model numbers in the write-up were 500-image subset only; the headline table needs the same footing for all.
# Order: YOLO26s, YOLO26s with the one-to-one class branch kept FP32 (the fix), then YOLOv10s.
# Usage: bash scripts/run_fullval_s.sh [log_file]
set -u
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python
LOG=${1:-fullval_s.log}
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
run "YOLO26s" yolo26s.pt
run "YOLO26s o2o-cls-FP32" yolo26s.pt --keep-float '^/one2one_cv3[.]' --kf-tag o2ocls
run "YOLOv10s" yolov10s.pt
echo "=== $(date +%H:%M:%S) full-val-s done" | tee -a "$LOG"
