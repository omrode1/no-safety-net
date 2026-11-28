#!/usr/bin/env bash
# Second-toolchain check (START_HERE §3.2), overnight 2026-11-29. 500-image subset, 512 calibration images, 3 seeds.
#  A. NNCF's PTQ algorithm on the ONNX graph, executed in ORT simulation (exec emu): different algorithm, same execution.
#  B. OpenVINO-native: ONNX -> IR -> NNCF, executed on OpenVINO CPU INT8 (exec ov): different algorithm and runtime.
# The §6 guardrail stays on: a >10 AP drop stops that setting (an OpenVINO-native probe hit -10.4 AP on the NMS head).
# Usage: bash scripts/run_toolchains.sh [log_file]
set -u
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python
LOG=${1:-toolchains.log}
EMU=()
run() {  # label model phase3b? extra-args...
  local label=$1 model=$2 do3b=$3; shift 3
  echo "=== $(date +%H:%M:%S) $label: phase2" | tee -a "$LOG"
  local out; out=$(mktemp)
  if $PY -m src.phase2 --weights "$model" --no-fp16 "$@" 2>&1 | tee -a "$LOG" >"$out" && [ "${PIPESTATUS[0]}" -eq 0 ]; then
    local src; src=$(grep -a "^run dir:" "$out" | head -1 | sed 's/^run dir: //' | tr -d '[:cntrl:]')
    echo "=== $(date +%H:%M:%S) $label: phase3 on $src" | tee -a "$LOG"
    $PY -m src.phase3 --source "$src" >>"$LOG" 2>&1 || echo "!!! phase3 failed $label" | tee -a "$LOG"
    if [ "$do3b" = yes ]; then $PY -m src.phase3b --source "$src" >>"$LOG" 2>&1 || echo "!!! phase3b failed $label" | tee -a "$LOG"; EMU+=("$src"); fi
  else
    echo "!!! phase2 stopped $label (guardrail or error; see log)" | tee -a "$LOG"
  fi
  rm -f "$out"
}
for m in yolo26n yolov10n; do
  run "$m NNCF (ORT emu)" "$m.pt" yes --quantizer nncf --exec emu
  run "$m NNCF+OpenVINO (OV CPU)" "$m.pt" no --quantizer nncf-ov --exec ov
done
echo "=== $(date +%H:%M:%S) margin analysis (ORT MinMax baselines + NNCF emu)" | tee -a "$LOG"
ARGS=(--source runs/2026-11-28_phase2-yolo26n-subset500_172623 --source runs/2026-11-28_phase2-yolov10n-subset500_190724)
for s in "${EMU[@]}"; do ARGS+=(--source "$s"); done
$PY -m src.margin_analysis "${ARGS[@]}" >>"$LOG" 2>&1 || echo "!!! margin failed" | tee -a "$LOG"
echo "=== $(date +%H:%M:%S) toolchains done" | tee -a "$LOG"
