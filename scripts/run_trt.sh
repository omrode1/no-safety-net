#!/usr/bin/env bash
# TensorRT INT8 on the laptop GPU (src/trt.py), YOLO26n and YOLOv10n, 500-image subset, seeds 0 1 2.
# Per model, four settings:
#   qdq        the study's ORT QDQ model (all INT8), explicit quantization on TensorRT
#   qdq-o2oclsout  same, with the 3 one-to-one class output convs in float (fix (b), smallest)
#   cal        TensorRT's own MinMax calibration, INT8+FP16, as Ultralytics' TensorRT<=10 exporter without its head rule
#   cal-headout    same, with the 12 head output convs constrained to FP16 (Ultralytics' head rule)
# Then Phase 3 (P1-P5 + bootstrap CIs) on each run. Log: trt.log.
# Optional first argument: a run dir to RESUME as the first setting (yolo26n qdq), after an interruption.
# Runs detached on this 7.4 GB laptop (Claude Code's low-memory reaper kills tracked background shells; NOTES).
set -u
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1 NSN_MIN_FREE_GB=2.0  # an engine build peaks near 2 GB of host RAM
RESUME=${1:-}
PY=.venv/Scripts/python
HEADOUT='^/(one2one_)?cv[23][.][0-9]/(one2one_)?cv[23][.][0-9][.]2/Conv$'
O2OCLSOUT='^/one2one_cv3[.][0-9]/one2one_cv3[.][0-9][.]2/Conv$'

p2() {  # label, phase2 args...
  local label=$1; shift
  echo "=== $label: phase2 $*  [$(date +%H:%M)]"
  local out dir
  if [ -n "$RESUME" ]; then  # resume once, then new runs
    dir=$RESUME; RESUME=
    out=$($PY -m src.phase2 --resume "$dir" 2>&1); echo "$out"  # no tee /dev/stderr: under Git Bash it reopens (truncates) the log
  else
    out=$($PY -m src.phase2 --no-fp16 --exec trt "$@" 2>&1); echo "$out"  # no tee /dev/stderr: under Git Bash it reopens (truncates) the log
    dir=$(echo "$out" | sed -n 's/^run dir: //p' | tr -d '\r')
  fi
  if ! echo "$out" | grep -q '^done ->'; then echo "!!! $label failed ($dir)"; return 1; fi
  echo "=== $label: phase3 $dir  [$(date +%H:%M)]"
  $PY -m src.phase3 --source "$dir" 2>&1 | grep -E "run dir|done|Error|error" || echo "!!! $label phase3 failed"
}

for w in yolo26n yolov10n; do
  p2 "$w qdq"           --weights $w.pt --act s8sym --exec emu trt
  p2 "$w qdq-o2oclsout" --weights $w.pt --act s8sym --exec emu trt --keep-float "$O2OCLSOUT" --kf-tag o2oclsout
  p2 "$w cal"           --weights $w.pt --quantizer trt
  p2 "$w cal-headout"   --weights $w.pt --quantizer trt --keep-float "$HEADOUT" --kf-tag headout
done
echo "TRT QUEUE DONE [$(date +%H:%M)]"
