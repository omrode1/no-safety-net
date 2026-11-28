#!/usr/bin/env bash
# s-size replication (overnight 2026-11-29): do the nano findings hold at the next model size?
# Per model: Phase 0 sanity (500-image subset), Phase 2 (FP32 ref, FP16, INT8 MinMax-512 x 3 seeds, emu), Phase 3, Phase 3b,
# then one margin analysis over both s models and the nano baselines, and the dose figure.
# Race-safe: Phase 3/3b use the run dir that Phase 2 itself prints.
# Usage: bash scripts/run_small_models.sh [log_file]
set -u
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python
LOG=${1:-small_models.log}
SRCS=()
for model in yolo26s.pt yolov10s.pt; do
  echo "=== $(date +%H:%M:%S) $model: phase0 sanity (subset)" | tee -a "$LOG"
  $PY -m src.phase0_sanity --weights "$model" >>"$LOG" 2>&1 || { echo "!!! phase0 failed $model, skipping" | tee -a "$LOG"; continue; }
  echo "=== $(date +%H:%M:%S) $model: phase2" | tee -a "$LOG"
  out=$(mktemp)
  if $PY -m src.phase2 --weights "$model" --exec emu 2>&1 | tee -a "$LOG" >"$out" && [ "${PIPESTATUS[0]}" -eq 0 ]; then
    src=$(grep -a "^run dir:" "$out" | head -1 | sed 's/^run dir: //' | tr -d '[:cntrl:]')
    SRCS+=("$src")
    echo "=== $(date +%H:%M:%S) $model: phase3 + phase3b on $src" | tee -a "$LOG"
    $PY -m src.phase3 --source "$src" >>"$LOG" 2>&1 || echo "!!! phase3 failed $model" | tee -a "$LOG"
    $PY -m src.phase3b --source "$src" >>"$LOG" 2>&1 || echo "!!! phase3b failed $model" | tee -a "$LOG"
  else
    echo "!!! phase2 stopped $model" | tee -a "$LOG"
  fi
  rm -f "$out"
done
echo "=== $(date +%H:%M:%S) margin analysis (nano baselines + s models)" | tee -a "$LOG"
ARGS=(--source runs/2026-11-28_phase2-yolo26n-subset500_172623 --source runs/2026-11-28_phase2-yolov10n-subset500_190724)
for s in "${SRCS[@]}"; do ARGS+=(--source "$s"); done
$PY -m src.margin_analysis "${ARGS[@]}" >>"$LOG" 2>&1 || echo "!!! margin failed" | tee -a "$LOG"
$PY -m src.dose >>"$LOG" 2>&1 || echo "!!! dose failed" | tee -a "$LOG"
echo "=== $(date +%H:%M:%S) small models done" | tee -a "$LOG"
