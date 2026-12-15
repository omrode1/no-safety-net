#!/usr/bin/env bash
# Ultralytics' current TensorRT INT8 recipe (8.4.217+, TensorRT 11): NVIDIA ModelOpt ONNX PTQ with Entropy calibration
# (ModelOpt's default), the head's 12 output convs excluded (FP16), strongly typed engine (src/quantize_modelopt.py).
# Paper §3.6 found Entropy lets duplicates through the NMS-free head and called ModelOpt untested.
# Arms per model: the shipped recipe (headout excluded) and the same without the exclusion (what the exclusion buys).
# 500-image subset, 3 seeds, RTX 3050, TensorRT 10.15 built strongly typed (the TensorRT 11 build mode).
# SPLIT=full runs all 5000 val images with the streamed Phase 3 (dumps ~5 GB per arm are kept, §6), e.g.
#   SPLIT=full ONLY="n-mo-headout n-mo-o2ocls s-mo-headout s-mo-o2ocls" bash scripts/run_modelopt.sh
set -u
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1
PY=.venv/bin/python; [ -x "$PY" ] || PY=.venv/Scripts/python
[ -x .venv-modelopt/bin/python ] || { echo "needs .venv-modelopt (nvidia-modelopt[onnx]>=0.44, same torch), see src/quantize_modelopt.py"; exit 1; }
HEADOUT='^/(one2one_)?cv[23][.][0-9]/(one2one_)?cv[23][.][0-9][.]2/Conv$'
failed=0
SPLIT=${SPLIT:-subset500}
arm() {  # label, phase2 args...
  local label=$1; shift
  echo "=== $label: phase2 $*  [$(date +%H:%M)]"
  local out dir
  out=$($PY -m src.phase2 --split "$SPLIT" --no-fp16 --exec trt --quantizer modelopt --method entropy "$@" 2>&1 | grep -v -E '\[K|it/s|\[W\]|\[TRT\] \[W\]|modelopt\]\[onnx\] - (INFO|WARNING)')
  echo "$out" | tail -6
  dir=$(echo "$out" | sed -n 's/^run dir: //p' | tr -d '\r')
  echo "$out" | grep -q '^done ->' || { echo "!!! $label phase2 failed ($dir)"; echo "$out" | tail -15; failed=1; return; }
  local p3 rc p3mod=src.phase3; [ "$SPLIT" = full ] && p3mod=src.phase3_stream
  echo "=== $label: $p3mod $dir  [$(date +%H:%M)]"
  p3=$($PY -m $p3mod --source "$dir" 2>&1); rc=$?
  echo "$p3" | grep -E "run dir|^-> |done" | tail -3
  [ $rc -eq 0 ] || { echo "!!! $label phase3 failed (exit $rc)"; echo "$p3" | tail -5; failed=1; return; }
  local p3dir; p3dir=$(echo "$p3" | sed -n 's/^-> \(.*\)\/metrics.json$/\1/p' | tail -1)
  [ -n "$p3dir" ] && [ "$SPLIT" != full ] && $PY -m src.report_phase3 "$p3dir" > /dev/null && echo "summary: $p3dir/summary.md"
}
# + the whole one-to-one class branch (15 convs) excluded too: the §3.6 fix that stopped Entropy's duplicate leak in ORT.
O2OCLS_HEADOUT='^/(one2one_cv3[.]|(one2one_)?cv[23][.][0-9]/(one2one_)?cv[23][.][0-9][.]2/Conv$)'
ONLY=${ONLY:-}  # e.g. ONLY="n-mo-o2ocls s-mo-o2ocls" runs just those arms
want() { [ -z "$ONLY" ] || [[ " $ONLY " == *" $1 "* ]]; }
want n-mo-headout && arm n-mo-headout --weights yolo26n.pt --keep-float "$HEADOUT" --kf-tag headout
want n-mo         && arm n-mo         --weights yolo26n.pt
want s-mo-headout && arm s-mo-headout --weights yolo26s.pt --keep-float "$HEADOUT" --kf-tag headout
want s-mo         && arm s-mo         --weights yolo26s.pt
want n-mo-o2ocls  && arm n-mo-o2ocls  --weights yolo26n.pt --keep-float "$O2OCLS_HEADOUT" --kf-tag o2oclsheadout
want s-mo-o2ocls  && arm s-mo-o2ocls  --weights yolo26s.pt --keep-float "$O2OCLS_HEADOUT" --kf-tag o2oclsheadout
echo "MODELOPT DONE [$(date +%H:%M)]"
exit $failed
