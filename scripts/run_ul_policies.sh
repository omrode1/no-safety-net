#!/usr/bin/env bash
# Track 4 evidence: would Ultralytics' existing "keep head output layers in float" rule fix the one-to-one penalty?
# Ultralytics' TensorRT/ModelOpt export (and QAT) keeps the *bare* head output convs (cv2/cv3/one2one_*.x.2) in float;
# its ONNX INT8 export keeps none. Our earlier fix kept the whole one-to-one class branch (15 convs). This compares:
#   headout   : all six bare head output convs float per level (Ultralytics TensorRT policy)       -> 12 convs
#   o2oclsout : only the one-to-one class branch's bare output convs                                 -> 3 convs
# YOLO26n and YOLOv10n, 500-image subset, MinMax-512, 3 seeds, emulated INT8; then Phase 3 + margin analysis.
# Usage: bash scripts/run_ul_policies.sh [log_file]
set -u
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python
LOG=${1:-ul_policies.log}
SRCS=()
run() {  # label model extra-args...
  local label=$1 model=$2; shift 2
  echo "=== $(date +%H:%M:%S) $label: phase2" | tee -a "$LOG"
  local out; out=$(mktemp)
  if $PY -m src.phase2 --weights "$model" --exec emu --no-fp16 "$@" 2>&1 | tee -a "$LOG" >"$out" \
      && [ "${PIPESTATUS[0]}" -eq 0 ]; then
    local src; src=$(grep -a "^run dir:" "$out" | head -1 | sed 's/^run dir: //' | tr -d '[:cntrl:]')
    SRCS+=("$src")
    echo "=== $(date +%H:%M:%S) $label: phase3 on $src" | tee -a "$LOG"
    $PY -m src.phase3 --source "$src" >>"$LOG" 2>&1 || echo "!!! phase3 failed $label" | tee -a "$LOG"
  else
    echo "!!! phase2 stopped $label" | tee -a "$LOG"
  fi
  rm -f "$out"
}
HEADOUT='^/(one2one_)?cv[23][.][0-9]/(one2one_)?cv[23][.][0-9][.]2/Conv$'
O2OOUT='^/one2one_cv3[.][0-9]/one2one_cv3[.][0-9][.]2/Conv$'
for m in yolo26n yolov10n; do
  run "$m headout" $m.pt --keep-float "$HEADOUT" --kf-tag headout
  run "$m o2oclsout" $m.pt --keep-float "$O2OOUT" --kf-tag o2oclsout
done
ARGS=(); for s in "${SRCS[@]}"; do ARGS+=(--source "$s"); done
echo "=== $(date +%H:%M:%S) margin analysis" | tee -a "$LOG"
$PY -m src.margin_analysis "${ARGS[@]}" >>"$LOG" 2>&1 || echo "!!! margin analysis failed" | tee -a "$LOG"
echo "=== $(date +%H:%M:%S) ul-policies done" | tee -a "$LOG"
