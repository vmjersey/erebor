---
name: code_rigor_check
description: "Execution and interface rigor checklist for sandboxed Python tasks: inspect parent artefacts first, avoid consecutive writes without execution, forbid stubbed metrics, and report final code with verbatim stdout."
---

SKILL: Code Interface & Execution Rigor
- Each `execute` call runs in a fresh, stateless Podman container (`cwd=/work`). Run a quick `pip list` on your first execute call to discover installed packages (e.g. numpy, scipy, sympy, pandas, scikit-learn) and use vectorized libraries when available.
- Inspect parent artefacts FIRST: before importing or calling functions from `/work/parents/task-<pid>/`, call `read` on the parent file to verify exact function names, arguments, and return dict keys (never guess keys).
- Never call `write` consecutively without running `execute` in between; start with a small sanity sweep so scripts stay fast and well within the container timeout.
- Zero stubbing: never hardcode placeholder 0.0 values for requested metrics or terms; assert non-degenerate outputs.
- Reference-oracle cross-check: whenever implementing an optimized solver or algorithm (e.g. JPS, branch-and-bound, pruning), cross-check it against a simple brute-force/BFS reference oracle on small random and unsolvable/degenerate instances (asserting exact cost equality and `None`/unsolvable handling) before running large sweeps.
- Keep total stdout compact (< 2,500 chars) by printing clean summary tables and pass/fail assertions.
- Always execute the EXACT final script you submit, never claim PASS if exit code != 0 or any assertion failed, and include BOTH the final Python code and verbatim stdout in your deliverable.
