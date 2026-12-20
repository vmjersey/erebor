---
name: math-verifier
description: "Audit complex mathematical derivations, multi-step bounds, and exact formulas using batched symbolic/exact checks and final prose-stdout reconciliation. Load for complex proofs or when auditing parent theorems (skip if `proof_sanity_check` already covers a simple derivation)."
---

<mandates>
- Do NOT validate a derivation by reading it alone; write and execute 1–3 fast batched Python verification scripts (`write` -> `execute`) with explicit `assert` statements (`fractions.Fraction`, `sympy`, or small-$N$ exact checks) rather than dozens of micro-runs or large multi-seed sweeps.
- Check `query_graph` first to verify that every symbol, sign/polarity, counting convention (e.g., inclusive vs. exclusive), and cost model matches canonical definitions; flag any mismatch or unstated assumption (e.g., admissibility vs. consistency, positive vs. nonnegative weights, convexity) as a blocking error.
- Test boundary conditions, degenerate cases ($n = 0, 1, 2$, extreme limits), and equality attainment using exact arithmetic whenever discrete or rational.
- **Falsify-First Rule**: If verification uncovers a counterexample or broken step, do NOT fudge the proof—report the exact minimal failing instance, the broken step, and the sharpest true corrected/restricted theorem with explicit hypotheses.
- **Final Prose–Stdout Reconciliation**: Before writing your final response, re-read your final `execute` stdout verbatim; every constant, expansion count ($E$, $E_{\text{oracle}}$, $W$), inequality direction, and counterexample in your prose and tables must match that final stdout exactly, and every required theorem/proof must appear in full prose (use `PASS`/`FAIL` or `yes`/`no` in summary tables instead of bare `=False` tokens).
</mandates>

<workflow>
1. **Convention & Assumption Audit**: Query `query_graph` for canonical symbols/conventions, then list every explicit and implicit assumption required for each step in the derivation.
2. **Batched Symbolic & Exact Check**: Use Python (`sympy`, `fractions.Fraction`) with `assert` statements to verify closed-form algebra, recursions, limits, and small-$n$ exact values.
3. **Numerical Falsification**: In the same or a companion seeded script, stress-test the bound across boundary, degenerate, and adversarial inputs, printing the tightest margin and any violation to stdout.
4. **Reconciled Deliverable**: Include the complete formal proof/statements AND a compact audit summary table (`PASS`, `FAIL`, or `NEEDS_TIGHTENING`, seed/parameters, and any minimal counterexample) matching the final `execute` stdout verbatim.
</workflow>

<verification_gate>
The verification script must execute with exit code 0, use explicit `assert` checks, log its random seed and test parameters, and match every formula, table cell, and number in your final prose verbatim. Unexecuted code blocks do not count as verification.
</verification_gate>
