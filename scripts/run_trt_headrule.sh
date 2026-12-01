#!/usr/bin/env bash
# Why Ultralytics' TensorRT head rule (12 head output convs in FP16) left YOLO26n's object-loss gap at +4.5 pp
# while our 3-conv FP32 fix in the QDQ graph cut it to +1.3 pp (NOTES 2026-12-01). Two diagnostics, 3 seeds each:
#   headout32  the same 12 convs constrained to FP32 instead of FP16      -> is it the precision?
#   headoutin  12 convs in FP16 and the activations feeding them in FP16  -> is it the INT8 input activation?
set -u
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1 NSN_MIN_FREE_GB=2.0
PY=.venv/Scripts/python
RESUME=${1:-}  # optional: run dir to resume as the first diagnostic (headout32)
HEADOUT='^/(one2one_)?cv[23][.][0-9]/(one2one_)?cv[23][.][0-9][.]2/Conv$'
run() {
  local label=$1; shift
  echo "=== $label  [$(date +%H:%M)]"
  local out dir
  if [ -n "$RESUME" ]; then  # resume once after an interruption, then new runs
    dir=$RESUME; RESUME=
    out=$($PY -m src.phase2 --resume "$dir" 2>&1); echo "$out"  # no tee /dev/stderr: under Git Bash it reopens (truncates) the log
  else
    out=$($PY -m src.phase2 --weights yolo26n.pt --no-fp16 --exec trt --quantizer trt --keep-float "$HEADOUT" "$@" 2>&1); echo "$out"  # no tee /dev/stderr: under Git Bash it reopens (truncates) the log
    dir=$(echo "$out" | sed -n 's/^run dir: //p' | tr -d '\r')
  fi
  echo "$out" | grep -q '^done ->' || { echo "!!! $label failed ($dir)"; return 1; }
  echo "=== $label phase3 $dir  [$(date +%H:%M)]"
  $PY -m src.phase3 --source "$dir" 2>&1 | grep -E "run dir|Error" || echo "!!! $label phase3 failed"
}
run headout32 --kf-tag headout32 --trt-keep-dtype fp32
run headoutin --kf-tag headoutin --trt-keep-input
echo "HEADRULE DONE [$(date +%H:%M)]"
