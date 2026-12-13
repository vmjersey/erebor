---
name: statistical-rigor
description: "Enforce statistical validity in any multi-seed benchmark, ablation, scaling fit, or empirical comparison: adequate seed counts, 95% confidence intervals, paired tests, effect sizes, multiple-comparison corrections, and fair baseline tuning. Load whenever running or analyzing empirical comparisons, sweeps, or scaling fits."
---

<mandates>
- Never claim one method outperforms another (or report an empirical scaling exponent) from a single seed or point estimate; report sample size $N$ ($\ge 20$ seeds where compute permits), dispersion (std/IQR), and 95% confidence intervals.
- Use paired comparisons on identical seeds/instances across all baselines and give every baseline an equivalent hyperparameter/compute budget.
- Report effect sizes alongside exact p-values, and apply multiple-comparison correction (e.g., Holm-Bonferroni) when testing across multiple generators, datasets, or metrics.
</mandates>

<workflow>
1. **Experimental Design Check**: Verify all methods were evaluated on the exact same seeds, instances, canonical metric convention, and compute/tuning budgets.
2. **Uncertainty Quantification**: Compute mean, median, standard deviation/IQR, and 95% bootstrap confidence intervals across replicates (and $R^2$ + slope CI for scaling fits).
3. **Hypothesis Testing**: Run an appropriate paired test (Wilcoxon signed-rank or paired t-test after checking normality) and report exact p-values and effect sizes.
4. **Sensitivity & Negative Results**: Explicitly report any generators, seeds, or regimes where the proposed method tied or lost to a baseline.
</workflow>

<verification_gate>
Confirm every empirical comparison or scaling claim in the deliverable is backed by sample size $N$, 95% confidence intervals, a paired test statistic/p-value (or fit CI), and explicit disclosure of non-significant or negative comparisons.
</verification_gate>
