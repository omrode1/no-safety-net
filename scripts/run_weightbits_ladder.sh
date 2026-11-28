#!/usr/bin/env bash
# Weight-precision dose (NOTES 2026-11-28): 7- and 6-bit weights (per-channel, symmetric) + INT8 activations,
# MinMax-512, 3 seeds, emulated, both models. Probe on 100 images: 6-bit brings YOLOv10n to about -3.4 AP, inside
# YOLO26n's INT8 range; 5/4-bit collapse both models (-13 to -39 AP) and are left out.
# Each dose: Phase 2 then Phase 3 on the run dir that Phase 2 itself reports (race-safe; see run_dose_ladder.sh).
#
# Usage: bash scripts/run_weightbits_ladder.sh [log_file]
set -u
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python
LOG=${1:-weightbits_ladder.log}

for model in yolov10n.pt yolo26n.pt; do
  for bits in 7 6; do
    echo "=== $(date +%H:%M:%S) $model W${bits}A8: phase2" | tee -a "$LOG"
    out=$(mktemp)
    if $PY -m src.phase2 --weights "$model" --exec emu --no-fp16 --weight-bits "$bits" 2>&1 | tee -a "$LOG" >"$out" \
        && [ "${PIPESTATUS[0]}" -eq 0 ]; then
      src=$(grep -a "^run dir:" "$out" | head -1 | sed 's/^run dir: //' | tr -d '[:cntrl:]')
      echo "=== $(date +%H:%M:%S) $model W${bits}A8: phase3 on $src" | tee -a "$LOG"
      $PY -m src.phase3 --source "$src" >>"$LOG" 2>&1 || echo "!!! phase3 failed $model W$bits" | tee -a "$LOG"
    else
      echo "!!! phase2 stopped $model W$bits (guardrail or error)" | tee -a "$LOG"
    fi
    rm -f "$out"
  done
done
echo "=== $(date +%H:%M:%S) dose analysis" | tee -a "$LOG"
$PY -m src.dose >>"$LOG" 2>&1
echo "=== $(date +%H:%M:%S) weight-bits ladder done" | tee -a "$LOG"
