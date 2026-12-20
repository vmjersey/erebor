---
name: code_rigor_check
description: "Execution and interface rigor checklist for sandboxed Python tasks: inspect parent artefacts first, batch scripts via write+execute, forbid stubbed metrics, and report compact summary tables + artefact paths."
---

SKILL: Code Interface & Execution Rigor
- Each `execute` call runs in a fresh, stateless Podman container (`cwd=/work`). Check installed packages (`pip list` if needed) once and use vectorized libraries (`numpy`, `scipy`) when available.
- Inspect parent artefacts FIRST: before importing or calling functions from `/work/parents/task-<pid>/`, call `read` on the parent file to verify exact function names, arguments, and return dict keys (never guess keys).
- Write multi-line scripts to `.py` files via `write` and run the file via `execute` (`runpy.run_path('run.py')` or `subprocess`); never use `execute` for trivial shell inspections (`ls`, `cat`, `sed`) or ad-hoc string-replacement edits, and never call `write` consecutively on scripts without executing in between.
- Start with a fast 1-seed smoke check so full sweeps stay well within container timeout.
- Zero stubbing: never hardcode placeholder 0.0 values for requested metrics or terms; assert non-degenerate outputs.
- Reference-oracle cross-check: whenever implementing an optimized solver or algorithm (e.g. JPS, branch-and-bound, pruning), cross-check it against a simple brute-force/BFS reference oracle on small random and unsolvable/degenerate instances (asserting exact cost equality and `None`/unsolvable handling) before running large sweeps.
- Save full scripts (e.g. `run.py`) and large data (`summary.csv`, `metrics.json`) via `write` so downstream tasks access them at `/work/parents/task-<pid>/`. Keep stdout compact (< 2,500 chars) using clean summary tables (`PASS`/`FAIL` or `yes`/`no` rather than bare `=False` flags).
- Always finish with your full end-to-end verification `execute` call (never overwrite `last_execute.log` with a final `ls`/`cat` check), never claim PASS if exit code != 0 or any assertion failed, and keep your final written deliverable concise (artefact paths, configuration/seeds, summary table, and verbatim verification assertions — avoid pasting huge raw scripts or multi-hundred-line JSON dumps inline).
