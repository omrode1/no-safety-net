#!/usr/bin/env bash
# YOLO26s TensorRT trace (NOTES 2026-12-10). TensorRT's calibration damages the one-to-many (NMS) head: 7.2% of objects
# lost and the runner-up score falls ~0.09, while ORT's asymmetric MinMax recipe loses 2.9%. ORT with symmetric
# activations (s8sym, the only kind TensorRT calibration makes) reproduces that signature in CPU emulation, so the
# cause is the symmetric range, not TensorRT's kernels. This queue bisects WHERE: asymmetric everywhere, symmetric only
# on one group of activation tensors (--sym-tensors), CPU emulation, 3 seeds, 500 images, Phase 3 after each.
#   all    every activation (mechanism check; should come out close to s8sym, which also keeps biases float)
#   trunk  backbone + neck, shared by both heads
#   o2m    the one-to-many head's own tensors and outputs
#   o2o    the one-to-one head's own tensors and outputs
# Second split (after o2m alone reproduced most of the NMS-head signature): outputs vs hidden box / class tensors.
#   o2mout o2mbox o2mcls   the one-to-many head's 6 output logits / hidden cv2 (box) / hidden cv3 (class) tensors
#   o2oout                 the one-to-one head's outputs only (TensorRT keeps head outputs float; does that spare it?)
# Third split: tensor kind. ORT's QDQ recipe quantizes each Conv's pre-activation output AND the post-SiLU Mul output;
# TensorRT fuses Conv+SiLU, so it quantizes only the Mul outputs (engine layer report, NOTES 2026-12-10).
#   o2mclsmul o2mclsconv   one-to-many class branch: post-SiLU Mul outputs / pre-activation Conv outputs
#   o2omul o2oconv         one-to-one head (box + class): the same two kinds
# Usage: bash scripts/run_sym_bisect.sh [arm ...]   (default: all trunk o2m o2o)
set -u
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1 NSN_MIN_FREE_GB=2.0
PY=.venv/bin/python; [ -x "$PY" ] || PY=.venv/Scripts/python  # Linux / Windows venv layout
declare -A RX=([all]='.' [trunk]='^(images$|/layers[.]|onnx::)' [o2m]='^(/cv[23][.]|o2m_)' [o2o]='^(/one2one_cv[23][.]|o2o_)'
         [o2mout]='^o2m_' [o2mbox]='^/cv2[.]' [o2mcls]='^/cv3[.]' [o2oout]='^o2o_'
         [o2mclsmul]='^/cv3[.].*Mul_output' [o2mclsconv]='^/cv3[.].*Conv_output'
         [o2omul]='^/one2one_cv[23][.].*Mul_output' [o2oconv]='^/one2one_cv[23][.].*Conv_output')

failed=0
for arm in ${*:-all trunk o2m o2o}; do  # several args or one quoted list both work
  echo "=== $arm: phase2 --sym-tensors '${RX[$arm]}'  [$(date +%H:%M)]"
  out=$($PY -m src.phase2 --no-fp16 --weights yolo26s.pt --act s8 --exec emu \
          --sym-tensors "${RX[$arm]}" --sym-tag "$arm" 2>&1 | grep -v -E '\[K|it/s')
  echo "$out"  # captured then echoed (no tee /dev/stderr: Git Bash truncates the log, NOTES 2026-12-01)
  dir=$(echo "$out" | sed -n 's/^run dir: //p' | tr -d '\r')
  if ! echo "$out" | grep -q '^done ->'; then echo "!!! $arm failed ($dir)"; failed=1; continue; fi
  echo "=== $arm: phase3 $dir  [$(date +%H:%M)]"
  p3=$($PY -m src.phase3 --source "$dir" 2>&1); rc=$?  # judge by exit code: a traceback also contains "Error"
  echo "$p3" | grep -E "run dir|^->"
  [ $rc -eq 0 ] || { echo "!!! $arm phase3 failed (exit $rc)"; echo "$p3" | tail -5; failed=1; }
done
echo "SYM-BISECT DONE [$(date +%H:%M)]$([ $failed -eq 0 ] || echo ' WITH FAILURES')"
exit $failed
