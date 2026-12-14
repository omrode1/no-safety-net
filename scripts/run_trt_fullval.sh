#!/usr/bin/env bash
# Full val2017 (5000 images) for the TensorRT results of §3.5 / §4, which so far use the 500-image subset only.
# RTX 3050, TensorRT's own calibration (setting ii), 3 seeds. Per model: all-INT8, and the fix that works on this GPU
# (12 head output convs + their producing Conv+SiLU in FP16, --trt-keep-input compute; NOTES 2026-12-11).
# Phase 3 is the streamed variant (src.phase3_stream), as for the CPU full-val headline.
#
# Disk: each arm keeps ~5 GB of raw predictions (§6: keep dumps, never delete runs/). Before each arm the script waits
# until MIN_FREE_GB is free (polls every 5 min, up to WAIT_H hours), so it can start while space is still being freed.
# Resume: RESUME_<label>=<phase2 run dir> continues that arm's run (phase2 --resume skips finished steps; move a
# half-written dump to <run>/dumps_partial/ first, never delete it, §6), e.g. RESUME_n_int8=runs/..._144721.
# Usage: nohup bash scripts/run_trt_fullval.sh > trt_fullval.log 2>&1 &
set -u
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1
PY=.venv/bin/python; [ -x "$PY" ] || PY=.venv/Scripts/python
MIN_FREE_GB=${MIN_FREE_GB:-7}
WAIT_H=${WAIT_H:-12}
HEADOUT='^/(one2one_)?cv[23][.][0-9]/(one2one_)?cv[23][.][0-9][.]2/Conv$'
failed=0

free_gb() { df -BG --output=avail . | tail -1 | tr -dc '0-9'; }
wait_disk() {
  local t=0
  while [ "$(free_gb)" -lt "$MIN_FREE_GB" ]; do
    [ $t -eq 0 ] && echo "... waiting for ${MIN_FREE_GB} GB free (now $(free_gb) GB)  [$(date +%H:%M)]"
    t=$((t + 300)); [ $t -gt $((WAIT_H * 3600)) ] && return 1
    sleep 300
  done
}

arm() {  # label, phase2 args...
  local label=$1; shift
  wait_disk || { echo "!!! $label skipped: disk still below ${MIN_FREE_GB} GB after ${WAIT_H} h"; failed=1; return; }
  local out dir resume_var="RESUME_${label//-/_}"
  if [ -n "${!resume_var:-}" ]; then
    dir=${!resume_var}
    echo "=== $label: phase2 --resume $dir  [$(date +%H:%M), $(free_gb) GB free]"
    out=$($PY -m src.phase2 --resume "$dir" 2>&1 | grep -v -E '\[K|it/s|\[W\]')
  else
    echo "=== $label: phase2 --split full $*  [$(date +%H:%M), $(free_gb) GB free]"
    out=$($PY -m src.phase2 --split full --no-fp16 --exec trt --quantizer trt "$@" 2>&1 | grep -v -E '\[K|it/s|\[W\]')
    dir=$(echo "$out" | sed -n 's/^run dir: //p' | tr -d '\r')
  fi
  echo "$out" | tail -6
  echo "$out" | grep -q '^done ->' || { echo "!!! $label phase2 failed ($dir)"; failed=1; return; }
  echo "=== $label: phase3_stream $dir  [$(date +%H:%M)]"
  local p3 rc
  p3=$($PY -m src.phase3_stream --source "$dir" 2>&1); rc=$?
  echo "$p3" | grep -E "^run dir|^-> " | tail -2
  [ $rc -eq 0 ] || { echo "!!! $label phase3_stream failed (exit $rc)"; echo "$p3" | tail -5; failed=1; }
}
arm n-int8 --weights yolo26n.pt
arm n-fix  --weights yolo26n.pt --keep-float "$HEADOUT" --kf-tag headoutinc --trt-keep-input compute
arm s-int8 --weights yolo26s.pt
arm s-fix  --weights yolo26s.pt --keep-float "$HEADOUT" --kf-tag headoutinc --trt-keep-input compute
echo "FULLVAL DONE [$(date +%H:%M), $(free_gb) GB free]"
exit $failed
