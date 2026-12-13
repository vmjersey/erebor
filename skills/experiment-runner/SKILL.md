---
name: experiment-runner
description: "Design, execute, and log reproducible empirical benchmarks, ablations, and scaling sweeps with pinned seeds, canonical harness conventions, confidence intervals, and runtime budgeting. Load when testing hypotheses via simulation or dataset evaluation."
---

<mandates>
- Check `query_graph` first to match canonical metric definitions, counting conventions, and baseline names; explicitly tag the harness/convention used and never reuse an existing generator or method name for a modified implementation.
- Pin all random seeds, hyperparameters, and library versions in config before running; use $\ge 20$ paired seeds/replicates where compute permits (if fewer, state the runtime justification explicitly) and report mean, dispersion (std/IQR), and 95% confidence intervals (load `statistical-rigor` for formal hypothesis tests or multi-baseline comparisons).
- Always include at least one naive baseline and one established reference method evaluated on identical seeds/instances.
- Budget wall-clock time via a smoke test so the full run finishes comfortably within container timeout; never overwrite previous run directories (`results/<run_id>/`).
- Print the complete configuration, seed list, and summary metrics table directly to stdout, and ensure every number in your final response matches the last `execute` stdout verbatim (clearly distinguish executed measurements from analytical estimates).
</mandates>

<workflow>
1. **Spec & Convention Check**: Query `query_graph` for canonical metrics/baselines, then write `results/<run_id>/config.yaml` defining generators/datasets, counting convention, baselines, pinned seed list, and sweep parameters.
2. **Dry Run & Time Budget**: Execute a minimal 1-seed / small-size smoke test, verify metric invariants via `assert`, and extrapolate total wall-clock time to ensure it fits safely within container timeout.
3. **Full Execution**: Run the full paired sweep, capture output to `results/<run_id>/run.log`, and print a compact summary table (sample size $N$, mean, std, 95% CI, worst-case quantiles) directly to stdout.
4. **Summary & Audit**: Save structured statistics to `results/<run_id>/metrics.json` and transcribe the exact stdout summary table into your final deliverable.
</workflow>

<verification_gate>
Confirm `config.yaml`, `run.log`, and `metrics.json` exist with no `NaN`/`Inf` in primary metrics, the canonical convention and seed count $N$ are stated, and every reported number in the deliverable matches the last `execute` stdout verbatim.
</verification_gate>
