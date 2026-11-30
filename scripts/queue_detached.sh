#!/usr/bin/env bash
# Unattended queue for the 2026-11-30 plan, started as a detached process (Claude Code's low-memory stop ended two
# tracked background runs; Om approved running detached, NOTES 2026-11-30). One job at a time, smallest first.
# Safeguards: phase2 waits for NSN_MIN_FREE_GB free RAM before each step; a failed setting is retried once
# (partial dumps moved aside to dumps_partial/, never deleted, §6); a second failure skips that setting.
# Usage: bash scripts/queue_detached.sh   (log: queue.log; progress lines start with '===' or '!!!')
set -u
cd "$(dirname "$0")/.."
export NSN_MIN_FREE_GB=1.5 PYTHONUNBUFFERED=1
PY=.venv/Scripts/python
RF=.venv-rfdetr/Scripts/python
LOG=queue.log
say() { echo "=== $(date +%H:%M:%S) $*" | tee -a "$LOG"; }
bad() { echo "!!! $(date +%H:%M:%S) $*" | tee -a "$LOG"; }
LAST=""

aside_partial() {  # move dumps without a finished step record out of the way
  local run=$1 d
  for d in "$run"/dumps/*/; do
    [ -d "$d" ] || continue
    local n; n=$(basename "$d")
    if [ ! -f "$run/steps/$n.json" ]; then
      mkdir -p "$run/dumps_partial"; mv "$d" "$run/dumps_partial/${n}_$(date +%H%M%S)"; say "moved partial dump $n aside"
    fi
  done
}

p2() {  # label (new|<run dir>) args... ; sets LAST to the run dir or "" on failure
  local label=$1 target=$2; shift 2
  local out; out=$(mktemp) run=""
  if [ "$target" = new ]; then
    say "$label: phase2 (new)"
    $PY -m src.phase2 "$@" 2>&1 | tee -a "$LOG" >"$out"; local rc=${PIPESTATUS[0]}
    run=$(grep -a "^run dir:" "$out" | head -1 | sed 's/^run dir: //' | tr -d '[:cntrl:]')
  else
    run=$target; aside_partial "$run"; say "$label: phase2 (resume $run)"
    $PY -m src.phase2 --resume "$run" 2>&1 | tee -a "$LOG" >"$out"; local rc=${PIPESTATUS[0]}
  fi
  if [ "$rc" -ne 0 ] && [ -n "$run" ] && ! grep -aq "STOP (§6)" "$out"; then
    bad "$label: phase2 failed (exit $rc), retrying once"
    aside_partial "$run"
    $PY -m src.phase2 --resume "$run" 2>&1 | tee -a "$LOG" >"$out"; rc=${PIPESTATUS[0]}
  fi
  rm -f "$out"
  if [ "$rc" -ne 0 ]; then bad "$label: phase2 gave up (exit $rc)"; LAST=""; else LAST=$run; fi
}

# ---- A. Ultralytics head-output rule vs one-to-one class branch (nano, subset)
SRCS=()
for spec in "yolo26n headout|runs/2026-11-30_phase2-yolo26n-subset500_122051" \
            "yolo26n o2oclsout|runs/2026-11-30_phase2-yolo26n-subset500_122418" \
            "yolov10n headout|new|--weights yolov10n.pt --exec emu --no-fp16 --keep-float ^/(one2one_)?cv[23][.][0-9]/(one2one_)?cv[23][.][0-9][.]2/Conv$ --kf-tag headout" \
            "yolov10n o2oclsout|new|--weights yolov10n.pt --exec emu --no-fp16 --keep-float ^/one2one_cv3[.][0-9]/one2one_cv3[.][0-9][.]2/Conv$ --kf-tag o2oclsout"; do
  IFS='|' read -r label target args <<<"$spec"
  # shellcheck disable=SC2086
  p2 "$label" "$target" $args
  if [ -n "$LAST" ]; then
    SRCS+=(--source "$LAST"); say "$label: phase3"
    $PY -m src.phase3 --source "$LAST" >>"$LOG" 2>&1 || bad "$label: phase3 failed"
  fi
done
if [ ${#SRCS[@]} -gt 0 ]; then say "A: margin analysis"; $PY -m src.margin_analysis "${SRCS[@]}" >>"$LOG" 2>&1 || bad "A: margin analysis failed"; fi
say "A done"

# ---- B. RF-DETR nano appendix (own venv)
say "B: rfdetr export"
if [ -f weights/rfdetr_nano_fp32.onnx ] || $RF -m src.rfdetr_appendix export --size nano >>"$LOG" 2>&1; then
  say "B: rfdetr run"
  $RF -m src.rfdetr_appendix run --size nano 2>&1 | tee -a "$LOG" | grep -a "^run dir:" >/dev/null || bad "B: rfdetr run failed"
else
  bad "B: rfdetr export failed"
fi
say "B done"

# ---- C. s models, full val
p2 "YOLO26s full" runs/2026-11-30_phase2-yolo26s-full_102249
[ -n "$LAST" ] && { say "YOLO26s full: phase3_stream"; $PY -m src.phase3_stream --source "$LAST" >>"$LOG" 2>&1 || bad "YOLO26s phase3_stream failed"; }
p2 "YOLO26s o2ocls full" new --weights yolo26s.pt --split full --exec emu --no-fp16 --keep-float '^/one2one_cv3[.]' --kf-tag o2ocls
[ -n "$LAST" ] && { say "YOLO26s o2ocls: phase3_stream"; $PY -m src.phase3_stream --source "$LAST" >>"$LOG" 2>&1 || bad "YOLO26s o2ocls phase3_stream failed"; }
p2 "YOLOv10s full" new --weights yolov10s.pt --split full --exec emu --no-fp16
[ -n "$LAST" ] && { say "YOLOv10s full: phase3_stream"; $PY -m src.phase3_stream --source "$LAST" >>"$LOG" 2>&1 || bad "YOLOv10s phase3_stream failed"; }
say "QUEUE DONE"
