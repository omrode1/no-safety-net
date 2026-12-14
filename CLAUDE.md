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

## Current status (2026-12-14)
- Paper v1.0 is final for arXiv: tag `writeup-v1.0-rc4` plus the date-line change on main. Upload:
  `python paper/md2tex.py --arxiv` builds `paper/arxiv.tar.gz`.
- arXiv submission is waiting on a cs.CV endorsement (first-time submitter; asked Glenn Jocher on 2026-12-14). Once it is
  live, add the arXiv ID to README.md, CITATION.cff and the README BibTeX.
- Colab was tried for GPU offload and dropped (free-tier VMs were reclaimed mid-run). Use the local GPU.
- Open, not started: test Ultralytics' current TensorRT INT8 path (ModelOpt Entropy calibration, paper §3.6 calls it
  untested); YOLO26m for scale; YOLOv10 TensorRT full val; venue shortlist; ORT bug-2 PR (needs Om's CLA).
