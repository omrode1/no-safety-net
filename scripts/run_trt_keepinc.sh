#!/usr/bin/env bash
# Accuracy of the TensorRT "head convs + their inputs in FP16" engine as it can be built on the RTX 3050
# (--trt-keep-input compute: the producing Conv+SiLU also runs FP16; NOTES 2026-12-11). Its latency was measured in
# runs/2026-12-11_latency-trt_161151; this gives it measured accuracy. n also gets a same-GPU all-INT8 baseline
# (the §3.5 n numbers are from the GTX 1650 Ti); the s baseline exists (runs/2026-12-10_phase3-..._115819).
set -u
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1
PY=.venv/bin/python; [ -x "$PY" ] || PY=.venv/Scripts/python
HEADOUT='^/(one2one_)?cv[23][.][0-9]/(one2one_)?cv[23][.][0-9][.]2/Conv$'
failed=0
arm() {  # label, phase2 args...
  local label=$1; shift
  echo "=== $label: phase2 $*  [$(date +%H:%M)]"
  local out dir
  out=$($PY -m src.phase2 --no-fp16 --exec trt --quantizer trt "$@" 2>&1 | grep -v -E '\[K|it/s|\[W\]')
  echo "$out" | tail -6
  dir=$(echo "$out" | sed -n 's/^run dir: //p' | tr -d '\r')
  echo "$out" | grep -q '^done ->' || { echo "!!! $label phase2 failed ($dir)"; failed=1; return; }
  echo "=== $label: phase3 $dir  [$(date +%H:%M)]"
  local p3 rc
  p3=$($PY -m src.phase3 --source "$dir" 2>&1); rc=$?
  echo "$p3" | grep -E "run dir|^-> |done" | tail -3
  [ $rc -eq 0 ] || { echo "!!! $label phase3 failed (exit $rc)"; echo "$p3" | tail -5; failed=1; return; }
  local p3dir; p3dir=$(echo "$p3" | sed -n 's/^-> \(.*\)\/metrics.json$/\1/p' | tail -1)
  [ -n "$p3dir" ] && $PY -m src.report_phase3 "$p3dir" > /dev/null && echo "summary: $p3dir/summary.md"
}
arm n-int8   --weights yolo26n.pt
arm n-headoutinc --weights yolo26n.pt --keep-float "$HEADOUT" --kf-tag headoutinc --trt-keep-input compute
arm s-headoutinc --weights yolo26s.pt --keep-float "$HEADOUT" --kf-tag headoutinc --trt-keep-input compute
echo "KEEPINC DONE [$(date +%H:%M)]"
exit $failed
