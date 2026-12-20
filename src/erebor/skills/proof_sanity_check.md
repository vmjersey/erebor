---
name: proof_sanity_check
description: "Numerical and symbolic sanity-check checklist for mathematical proofs, inequalities, and bounds using batched Python assertions, a falsify-first rule, and final prose-stdout reconciliation."
---

SKILL: Proof & Formula Sanity Check
- Before finalizing any inequality, recursion, conservation law, or bound, run 1–3 fast batched Python sanity scripts via `execute` (`write` -> `execute`, using `fractions.Fraction`, `sympy`, or small-$N$ exact checks) rather than dozens of micro-runs or large multi-seed parameter sweeps.
- Use explicit `assert` statements (e.g. normalization/conservation invariants hold, bound holds on every tested point, equality example attains the exact constant) so violations fail loudly instead of printing `False`.
- FALSIFY-FIRST RULE: if your script finds a counterexample showing a requested lemma, unimodality claim, or unconditional bound is false as stated, DO NOT fudge the proof — report the exact counterexample, state the sharpest true corrected/restricted theorem with explicit hypotheses, and prove + verify it.
- Explicitly check causality and information-leakage constraints: ensure no step depends on unobserved future or held-out data, and test degenerate/boundary edge cases.
- Final prose–stdout reconciliation: re-read your final `execute` stdout verbatim before writing; every constant, expansion count, and counterexample in your prose and tables must match that stdout exactly, and every required theorem/proof must appear in full prose (never submit only script output).
