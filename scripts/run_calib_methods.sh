#!/usr/bin/env bash
# Calibrator sweep (NOTES 2026-12-02): does the NMS-free penalty depend on MinMax calibration?
# ORT Percentile (99.999, 2048 bins) and Entropy (KL, 2048 bins as TensorRT), streamed one image at a time by
# src.quantize.streaming_histograms (two passes; equal to ORT's in-memory histograms). 512 calibration images,
# 3 seeds, emulated INT8, 500-image subset: the same setting as the MinMax baselines. Phase 3 after each run.
# Usage: bash scripts/run_calib_methods.sh [log_file]
set -u
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1 NSN_MIN_FREE_GB=1.0
PY=.venv/Scripts/python
LOG=${1:-calib_methods.log}

run() {  # model method
  local model=$1 method=$2 out src
  echo "=== $(date +%H:%M:%S) $model $method: phase2" | tee -a "$LOG"
  out=$(mktemp)
  if $PY -m src.phase2 --weights "$model" --exec emu --no-fp16 --method "$method" 2>&1 | tee -a "$LOG" >"$out" \
     && [ "${PIPESTATUS[0]}" -eq 0 ]; then
    src=$(grep -a "^run dir:" "$out" | head -1 | sed 's/^run dir: //' | tr -d '[:cntrl:]')
    echo "=== $(date +%H:%M:%S) $model $method: phase3 on $src" | tee -a "$LOG"
    $PY -m src.phase3 --source "$src" >>"$LOG" 2>&1 || echo "!!! phase3 failed $model $method" | tee -a "$LOG"
  else
    echo "!!! phase2 stopped $model $method (guardrail or error), see log" | tee -a "$LOG"
  fi
  rm -f "$out"
}

for model in yolo26n.pt yolov10n.pt; do
  for method in percentile entropy; do run "$model" "$method"; done
done
echo "=== $(date +%H:%M:%S) calib-methods done" | tee -a "$LOG"
