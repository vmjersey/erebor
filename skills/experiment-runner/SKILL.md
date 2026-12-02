---
name: experiment-runner
description: Design, execute, and log reproducible empirical benchmarks and ablations. Load when testing hypotheses via simulation or dataset evaluation.
---

<mandates>
- Pin all random seeds, library versions, and hyperparameters in a config file before running.
- Never overwrite previous run directories; use timestamped or hash-indexed output paths (`results/<run_id>/`).
- Always include at least one naive baseline and one established reference method in every benchmark run.
</mandates>

<workflow>
1. **Spec**: Write `results/<run_id>/config.yaml` defining datasets/generators, metrics, baselines, and sweep parameters.
2. **Dry Run**: Execute a minimal 1-iteration smoke test to verify tensor shapes, metric calculations, and wall-clock time.
3. **Full Execution**: Run the benchmark and capture stdout/stderr to `results/<run_id>/run.log`.
4. **Summary**: Output aggregate statistics (mean, std, worst-case quantiles) to `results/<run_id>/metrics.json`.
</workflow>

<verification_gate>
Confirm `config.yaml`, `run.log`, and `metrics.json` all exist in the run directory and contain no `NaN` or `Inf` values in primary metrics.
</verification_gate>
