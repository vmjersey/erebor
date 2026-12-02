---
name: statistical-rigor
description: "Enforce statistical validity in empirical evaluations: paired tests, confidence intervals, effect sizes, multiple-comparison corrections, and fair baseline tuning. Load when analyzing experimental results or claiming empirical improvements."
---

<mandates>
- Never claim one method outperforms another from a single seed or point estimate; report sample size, dispersion, and 95% confidence intervals.
- Use paired comparisons on identical seeds/splits across all baselines and give every baseline an equivalent hyperparameter budget.
- Report effect sizes alongside p-values, and apply multiple-comparison correction (e.g. Holm-Bonferroni) when testing across multiple datasets or metrics.
</mandates>

<workflow>
1. **Experimental Design Check**: Verify all methods were evaluated on the exact same seeds, splits, and compute/tuning budgets.
2. **Uncertainty Quantification**: Compute mean, median, standard deviation, and 95% bootstrap confidence intervals across replicates.
3. **Hypothesis Testing**: Run an appropriate paired test (Wilcoxon signed-rank or paired t-test after checking normality) and report exact p-values and effect sizes.
4. **Sensitivity & Negative Results**: Explicitly report any datasets, seeds, or regimes where the proposed method tied or lost to a baseline.
</workflow>

<verification_gate>
Confirm every performance claim in the deliverable is backed by sample size $N$, 95% confidence intervals, a paired test statistic/p-value, and explicit disclosure of non-significant or negative comparisons.
</verification_gate>
