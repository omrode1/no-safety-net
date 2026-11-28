#!/usr/bin/env bash
# Class-branch experiment (NOTES 2026-11-28, margin analysis): is the one-to-one-selective INT8 shift caused by the
# one-to-one class branch's own quantization? Keep that branch in FP32 (o2ocls) and, as a control, the one-to-many
# class branch instead (o2mcls). MinMax-512, 3 seeds, emulated, both nano models. Then Phase 3, Phase 3b and the
# margin analysis against the plain-INT8 baselines.
#
# Usage: bash scripts/run_clsbranch.sh [log_file]
set -u
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python
LOG=${1:-clsbranch.log}
declare -A BASE=([yolo26n.pt]=runs/2026-11-28_phase2-yolo26n-subset500_172623
                 [yolov10n.pt]=runs/2026-11-28_phase2-yolov10n-subset500_190724)
SRCS=()

for model in yolo26n.pt yolov10n.pt; do
  for spec in "o2ocls|^/one2one_cv3[.]" "o2mcls|^/cv3[.]"; do
    tag=${spec%%|*}; rx=${spec#*|}
    echo "=== $(date +%H:%M:%S) $model keep-FP32 $tag ($rx): phase2" | tee -a "$LOG"
    out=$(mktemp)
    if $PY -m src.phase2 --weights "$model" --exec emu --no-fp16 --keep-float "$rx" --kf-tag "$tag" 2>&1 \
        | tee -a "$LOG" >"$out" && [ "${PIPESTATUS[0]}" -eq 0 ]; then
      src=$(grep -a "^run dir:" "$out" | head -1 | sed 's/^run dir: //' | tr -d '[:cntrl:]')
      SRCS+=("$src")
      echo "=== $(date +%H:%M:%S) $model $tag: phase3 + phase3b on $src" | tee -a "$LOG"
      $PY -m src.phase3 --source "$src" >>"$LOG" 2>&1 || echo "!!! phase3 failed $model $tag" | tee -a "$LOG"
      $PY -m src.phase3b --source "$src" >>"$LOG" 2>&1 || echo "!!! phase3b failed $model $tag" | tee -a "$LOG"
    else
      echo "!!! phase2 stopped $model $tag" | tee -a "$LOG"
    fi
    rm -f "$out"
  done
done
echo "=== $(date +%H:%M:%S) margin analysis" | tee -a "$LOG"
ARGS=()
for s in "${BASE[yolo26n.pt]}" "${BASE[yolov10n.pt]}" "${SRCS[@]}"; do ARGS+=(--source "$s"); done
$PY -m src.margin_analysis "${ARGS[@]}" >>"$LOG" 2>&1 || echo "!!! margin analysis failed" | tee -a "$LOG"
$PY -m src.dose >>"$LOG" 2>&1 || echo "!!! dose failed" | tee -a "$LOG"
echo "=== $(date +%H:%M:%S) cls-branch done" | tee -a "$LOG"
