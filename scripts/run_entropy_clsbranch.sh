#!/usr/bin/env bash
# Entropy + class branch (NOTES 2026-12-02): under 2048-bin Entropy calibration the NMS-free head leaks duplicates
# (YOLOv10n 0.27 -> 2.32 per image). Does keeping the one-to-one class branch in FP32 (o2ocls, the fix that removes
# the MinMax penalty) also stop the leak? If yes, the duplicates come from clipped class logits; if not, from the
# box branch or the backbone. Same setting as run_calib_methods.sh: 512 calibration images, 3 seeds, emulated INT8,
# 500-image subset. Phase 3 after each run.
# Usage: bash scripts/run_entropy_clsbranch.sh [log_file] [models] [variants]
#   models   default "yolo26n.pt yolov10n.pt" (nano, NOTES 2026-12-02); "yolo26s.pt yolov10s.pt" for the s replication
#   variants default "o2ocls"; add "plain" to also run Entropy without the fix (the s models had no Entropy baseline)
set -u
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1 NSN_MIN_FREE_GB=1.0
PY=.venv/Scripts/python
LOG=${1:-entropy_clsbranch.log}
MODELS=${2:-yolo26n.pt yolov10n.pt}
VARIANTS=${3:-o2ocls}

for model in $MODELS; do
  for v in $VARIANTS; do
    if [ "$v" = plain ]; then kf=(); else kf=(--keep-float "^/one2one_cv3[.]" --kf-tag o2ocls); fi
    echo "=== $(date +%H:%M:%S) $model entropy $v: phase2" | tee -a "$LOG"
    out=$(mktemp)
    if $PY -m src.phase2 --weights "$model" --exec emu --no-fp16 --method entropy "${kf[@]}" 2>&1          | tee -a "$LOG" >"$out" && [ "${PIPESTATUS[0]}" -eq 0 ]; then
      src=$(grep -a "^run dir:" "$out" | head -1 | sed 's/^run dir: //' | tr -d '[:cntrl:]')
      echo "=== $(date +%H:%M:%S) $model $v: phase3 on $src" | tee -a "$LOG"
      $PY -m src.phase3 --source "$src" >>"$LOG" 2>&1 || echo "!!! phase3 failed $model $v" | tee -a "$LOG"
    else
      echo "!!! phase2 stopped $model $v (guardrail or error), see log" | tee -a "$LOG"
    fi
    rm -f "$out"
  done
done
echo "=== $(date +%H:%M:%S) entropy-clsbranch done" | tee -a "$LOG"
