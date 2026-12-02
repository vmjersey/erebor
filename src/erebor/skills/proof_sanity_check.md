---
name: proof_sanity_check
description: "Numerical and symbolic sanity-check checklist for mathematical proofs, inequalities, and bounds using batched Python assertions and a falsify-first rule."
---

SKILL: Proof & Formula Sanity Check
- Before submitting any inequality, recursion, conservation law, or bound, run 1-3 batched Python sanity scripts via `execute` (combining edge cases, grid sweeps, and assertions into one script using `fractions.Fraction`, `sympy`, or `numpy` rather than 15+ micro-runs).
- Use explicit `assert` statements (e.g. normalization/conservation invariants hold, bound holds on every tested point, equality example attains the exact constant) so violations fail loudly instead of printing `False`.
- FALSIFY-FIRST RULE: if your script finds a counterexample showing a requested lemma, unimodality claim, or unconditional bound is false as stated, DO NOT fudge the proof — report the exact counterexample, state the sharpest true corrected/restricted theorem with explicit hypotheses, and prove + verify it.
- Explicitly check causality and information-leakage constraints: ensure no step depends on unobserved future or held-out data, and test degenerate/boundary edge cases.
- Never submit a deliverable or table that contradicts your last `execute` stdout.
