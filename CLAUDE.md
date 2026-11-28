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
- `gh` is at `C:\Program Files\GitHub CLI\gh.exe` (not on the Git Bash PATH).
