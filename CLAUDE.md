# CLAUDE.md
Read START_HERE.md first; it is the full brief for this project.
Follow the §6 guardrails (no runs/ overwrites, ask before >2 GB downloads or training, stop on >10 AP drop).
Decisions and the running lab log live in NOTES.md; read its "Decisions" section before planning work.
Om is learning while building: explain *why* in commits and NOTES, not just *what*.

## Git workflow
- **Big changes go through a branch + PR.** This covers architecture or pipeline changes (export / quantize / dump / metrics
  design), new modules, refactors, and any change that adds or removes a lot of files or code.
  Steps: create a branch (`feat/…`, `fix/…`, `exp/…`), commit, push, open a PR against `main` with `gh pr create`.
  The PR body says what changed and **why**.
- **Never merge without Om's explicit approval.** After CI is green, report the PR and stop. Merge
  (`gh pr merge --squash --delete-branch`) only when Om replies **"approve merge"** for that PR. Nothing else counts as approval
  ("go ahead", "looks good", approval of an earlier PR). Milestone tags wait until the merge.
- **Small changes can go straight to `main`.** For example: NOTES.md log entries, typo fixes, one-line config tweaks.
- **Hard rule: commit identity.** Every commit and annotated tag in this repo uses
  `Om Rode <119610460+omrode1@users.noreply.github.com>` (author, committer and tagger). Set it per clone, not globally:
  `git config user.name "Om Rode"` and `git config user.email "119610460+omrode1@users.noreply.github.com"`. Check
  `git config user.email` before the first commit on any machine. Never commit with a work or personal email (the global
  config on the 3050 machine is a work identity). On 2026-12-15 history from 2026-12-11 on was rewritten to remove the work identity
  (main and tags trt-trace-26s, trt-latency, trt-fullval, writeup-v1.0-rc2..rc4 re-pushed, file trees unchanged).
- **No Claude attribution.** No `Co-Authored-By: Claude` trailer and no "Generated with Claude Code" footer in commits or PRs.
- Never commit data, weights, `.onnx` or prediction dumps (see `.gitignore`). Never rewrite pushed history on `main`.
- **Tests:** every metric in `src/metrics/` ships with known-answer tests in `tests/` (hand-checkable values).
  CI (`.github/workflows/tests.yml`) runs them on every PR; don't merge a red PR. Metric code must not import torch.
- **Prediction issues:** GitHub issues track P1–P5 (label `prediction`). Post evidence on the issue (run dir + figure),
  and close it only when the prediction is answered either way.
- **Milestone tags:** tag `main` at each finished phase (`phase0-sanity`, `phase1-export`, …) with `git tag -a` and push it,
  so any number in the write-up can cite the exact code that produced it.
- `gh`: on Windows it is at `C:\Program Files\GitHub CLI\gh.exe` (not on the Git Bash PATH); on Linux, if a system
  git config breaks it, run it as `GIT_CONFIG_NOSYSTEM=1 gh ...`.

## Setup on a new machine
- Environment: see README "Reproduce" (`requirements.lock` + TensorRT 10.15.1.29 `--no-deps`). Same versions everywhere
  (torch 2.14.1+cu126, ORT 1.32.0, Ultralytics 8.4.220, numpy 2.4.6), so results stay comparable.
- Data and weights are not in git: `python src/fetch_data.py` (COCO val2017 + the fixed calibration pool); Ultralytics
  downloads `yolo26n.pt` etc. on first use. Raw prediction dumps of past runs exist only on the machine that made them;
  every metric is recomputable by re-running the run's script.
- Tests: `pytest tests` (73 tests). If a ROS or other system pytest plugin breaks collection:
  `env -u PYTHONPATH PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest tests`. `upstream/` holds bug repros that are
  expected to fail on ORT 1.32.0; don't count them.
- Never delete `.venv` or `runs/` while a queue is running (NOTES 2026-12-14 incident).

## Current status (2026-12-15)
- Machines: the main box is Linux with an RTX 3050 6GB Laptop GPU (all paper numbers, PR #47's ModelOpt runs). A Windows
  laptop with a GTX 1650 Ti (4 GB) is used for writing and light work only. **GPU runs go on the 3050 machine only** (TensorRT
  picks different kernels per GPU, so numbers from other GPUs can't share a table).
- Paper: not submitted. arXiv is waiting on a cs.CV endorsement (asked Glenn Jocher on 2026-12-14). Until it arrives the
  paper is still a draft, so edits (e.g. a ModelOpt paragraph in §3.6) go straight into v1.0, no v2 needed. Base: tag
  `writeup-v1.0-rc4`; `python paper/md2tex.py --arxiv` builds `paper/arxiv.tar.gz`. Once live, add the arXiv ID to
  README.md, CITATION.cff and the README BibTeX.
- ModelOpt (Ultralytics' TensorRT 11 INT8 recipe): PR #47 merged 2026-12-15 (500-image results, NOTES 2026-12-14).
  Reported upstream as **ultralytics/ultralytics#27751** (issue only; Om: open a PR only if maintainers want one). Draft
  and history: `upstream/ultralytics-modelopt-o2o-duplicates/ISSUE.md`, NOTES 2026-12-15.
- **Next (on the 3050 machine):** full val2017 (5000 images) for the ModelOpt shipped recipe and the `one2one_cv3` fix,
  YOLO26n/s (`scripts/run_modelopt.sh` arms `*-mo-headout` and `*-mo-o2ocls`, ~2 h; needs `.venv-modelopt`). Ideally also
  run Ultralytics' own `modelopt_quantize_onnx` (with its dataloader) on the stock `export(format="onnx", nms=False)` model,
  build strongly typed on TRT 10.15 and `val()` INT8 vs FP16, so the only deviation from what ships is TensorRT 10 vs 11
  (maintainers' #27450 lesson: test the export as it ships, on full val). Then post the full-val numbers as a comment on
  #27751 (Om approves the text first), and add §3.6 paragraph to the paper.
- Colab was tried for GPU offload and dropped (free-tier VMs were reclaimed mid-run). Use the local GPU.
- Open, not started: YOLO26m for scale; YOLOv10 TensorRT full val; venue shortlist; ORT bug-2 PR (needs Om's CLA).
