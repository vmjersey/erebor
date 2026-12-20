---
name: experiment-runner
description: "Design, execute, and log reproducible multi-seed empirical benchmarks, ablations, and scaling sweeps with pinned seeds, confidence intervals, and runtime budgeting. Load for full multi-seed benchmark suites (skip on simple single-script tasks)."
---

<mandates>
- Check `query_graph` first to match canonical metric definitions, counting conventions, and baseline names; explicitly tag the harness/convention used and never reuse an existing generator or method name for a modified implementation.
- Write multi-line benchmark scripts (`run.py`) and large outputs (`summary.csv`, `metrics.json`) via `write` and execute the file cleanly via `execute`; never use `execute` for `ls`/`cat`/`sed` or ad-hoc string-slicing patches, and never end with a trivial inspection command that overwrites `last_execute.log`.
- Pin all random seeds, hyperparameters, and library versions before running; use $\ge 20$ paired seeds/replicates where compute permits (if fewer, state the runtime justification explicitly) and report mean, dispersion (std/IQR), and 95% confidence intervals (load `statistical-rigor` only if formal hypothesis tests are required).
- Always include at least one naive baseline and one established reference method evaluated on identical seeds/instances.
- Budget wall-clock time via a 1-seed smoke test first so the full run finishes comfortably within container timeout; cover ALL requested maps/variants (never skip failing cases silently).
- Print a compact summary table (< 2,500 chars stdout; use `PASS`/`FAIL` or `yes`/`no` rather than bare `=False` flags), save large metrics to workspace files (`summary.csv` / `metrics.json`), and keep your final deliverable concise (artefact paths, config/seeds, summary table, and verbatim verification assertions — never paste huge scripts or JSON dumps inline).
</mandates>

<workflow>
1. **Spec & Convention Check**: Query `query_graph` for canonical metrics/baselines and `read` parent contracts in `/work/parents/task-<pid>/`.
2. **Dry Run & Time Budget**: Write `run.py` via `write` and execute a minimal 1-seed smoke test asserting metric invariants and estimating wall-clock time.
3. **Full Execution**: Run the full paired sweep via `execute`, saving large outputs (`summary.csv`, `metrics.json`) in the workspace while printing a compact summary table (sample size $N$, mean, std, 95% CI) to stdout.
4. **Concise Summary & Audit**: Reference the saved artefact paths and transcribe the exact stdout summary table + assertion checks into your final deliverable.
</workflow>

<verification_gate>
Confirm the final `execute` run exited with code 0 with no `NaN`/`Inf` in primary metrics, the canonical convention and seed count $N$ are stated, saved artefact paths are listed, and every reported number matches the final `execute` stdout verbatim.
</verification_gate>
