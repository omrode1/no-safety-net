#!/usr/bin/env bash
# Dose-response ladder for P5 (NOTES 2026-11-28): does the NMS-free head's extra operating-point loss grow
# with overall INT8 damage? MinMax only: ORT's Percentile/Entropy calibrators hold every calibration image's
# activations in RAM, which this 7.4 GB laptop cannot afford.
#
# Per model and dose: Phase 2 (fp32 reference + INT8 seeds, emulated only) then Phase 3 on that run.
# A §6 guardrail stop (>10 AP lost) ends that dose only; the ladder continues and the stop is logged.
# The existing MinMax-512 per-channel runs are the "current" dose and are not repeated.
#
# Usage: bash scripts/run_dose_ladder.sh [log_file]
set -u
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python
LOG=${1:-dose_ladder.log}

run_dose() {  # model label extra-args...
  local model=$1 label=$2; shift 2
  echo "=== $(date +%H:%M:%S) $model $label: phase2 $*" | tee -a "$LOG"
  local out
  out=$(mktemp)
  if $PY -m src.phase2 --weights "$model" --exec emu --no-fp16 "$@" 2>&1 | tee -a "$LOG" >"$out" && [ "${PIPESTATUS[0]}" -eq 0 ]; then
    local src
    # The run dir this Phase 2 reported, not "the newest dir": a concurrent job once made "newest" point at
    # another, half-finished run and Phase 3 crashed on it (NOTES 2026-11-28 dose ladder).
    src=$(grep -a "^run dir:" "$out" | head -1 | sed 's/^run dir: //' | tr -d '[:cntrl:]')
    echo "=== $(date +%H:%M:%S) $model $label: phase3 on $src" | tee -a "$LOG"
    $PY -m src.phase3 --source "$src" >>"$LOG" 2>&1 || echo "!!! phase3 failed for $model $label" | tee -a "$LOG"
  else
    echo "!!! phase2 stopped for $model $label (guardrail or error), see log" | tee -a "$LOG"
  fi
  rm -f "$out"
}

for model in yolov10n.pt yolo26n.pt; do
  run_dose "$model" gentle  --n-calib 32   --seeds 0 1 2
  run_dose "$model" mild    --n-calib 128  --seeds 0 1 2
  run_dose "$model" strong  --n-calib 1024 --seeds 0
  run_dose "$model" harsh   --n-calib 512  --seeds 0 1 2 --per-tensor
done
echo "=== $(date +%H:%M:%S) ladder done" | tee -a "$LOG"
