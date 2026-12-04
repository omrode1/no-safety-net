#!/usr/bin/env bash
# TensorRT on the s models (NOTES 2026-12-04). The nano TensorRT results (NOTES 2026-12-01) were the paper's only real-kernel
# evidence, and "TensorRT checked on nano only" was a stated limit. Here: TensorRT's own MinMax calibration (INT8 + FP16 flags,
# the Ultralytics TensorRT path), 512 calibration images, 3 seeds, 500-image subset, three settings per model:
#   cal          no head rule
#   cal-headout  Ultralytics' head rule: 12 head output convs constrained to FP16
#   cal-headoutin  the same 12 convs in FP16 and their input activations in FP16 too (our fix, NOTES 2026-12-01)
# Phase 3 after each run.  Usage: bash scripts/run_trt_s.sh [models]   (default "yolo26s yolov10s")
set -u
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1 NSN_MIN_FREE_GB=2.0  # an engine build peaks near 2 GB of host RAM
PY=.venv/Scripts/python
MODELS=${1:-yolo26s yolov10s}
HEADOUT='^/(one2one_)?cv[23][.][0-9]/(one2one_)?cv[23][.][0-9][.]2/Conv$'

p2() {  # label, phase2 args...
  local label=$1; shift
  echo "=== $label: phase2 $*  [$(date +%H:%M)]"
  local out dir
  out=$($PY -m src.phase2 --no-fp16 --exec trt --quantizer trt "$@" 2>&1); echo "$out"  # no tee /dev/stderr (Git Bash truncates the log)
  dir=$(echo "$out" | sed -n 's/^run dir: //p' | tr -d '\r')
  if ! echo "$out" | grep -q '^done ->'; then echo "!!! $label failed ($dir)"; return 1; fi
  echo "=== $label: phase3 $dir  [$(date +%H:%M)]"
  $PY -m src.phase3 --source "$dir" 2>&1 | grep -E "run dir|Error|error" || echo "!!! $label phase3 failed"
}

for w in $MODELS; do
  p2 "$w cal"           --weights $w.pt
  p2 "$w cal-headout"   --weights $w.pt --keep-float "$HEADOUT" --kf-tag headout
  p2 "$w cal-headoutin" --weights $w.pt --keep-float "$HEADOUT" --kf-tag headoutin --trt-keep-input
done
echo "TRT-S DONE [$(date +%H:%M)]"
