#!/usr/bin/env bash
# Ultralytics' own TensorRT INT8 export as shipped (real TensorRT 11.5, .venv-trt11), full val2017, YOLO26n then s.
# Variants: fp16, int8 (shipped ModelOpt recipe), int8_o2ocls (+ one2one_cv3 excluded, ultralytics#27751's proposal).
# WAIT_FOR=<pattern> waits until no process matches it, so this queues behind another GPU run.
cd "$(dirname "$0")/.."
if [ -n "$WAIT_FOR" ]; then while pgrep -f "$WAIT_FOR" >/dev/null; do sleep 60; done; fi
for w in ${MODELS:-yolo26n.pt yolo26s.pt}; do
  echo "=== $w  [$(date +%H:%M)]"
  # REUSE_<stem>=<run dir> reuses that run's engines (val only), e.g. REUSE_yolo26n=runs/..._ul-shipped-trt11-yolo26n_...
  var="REUSE_${w%.pt}"; reuse=${!var:-}
  .venv-trt11/bin/python -m src.ul_shipped_check --weights "$w" ${reuse:+--reuse-run "$reuse"} || echo "!!! $w failed"
done
echo "UL SHIPPED DONE [$(date +%H:%M)]"
