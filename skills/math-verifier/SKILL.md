---
name: math-verifier
description: "Audit mathematical derivations, inequalities, exact formulas, and theoretical bounds using batched symbolic and numerical stress tests against canonical definitions. Load whenever proposing or auditing a proof, bound, or theoretical claim."
---

<mandates>
- Do NOT validate a derivation by reading it alone; write and execute 1–3 batched Python verification scripts with explicit `assert` statements (combining symbolic checks, boundary cases, and sweeps rather than many tiny micro-runs).
- Check `query_graph` first to verify that every symbol, sign/polarity, counting convention (e.g., inclusive vs. exclusive), and cost model matches canonical definitions; flag any mismatch or unstated assumption (e.g., admissibility vs. consistency, positive vs. nonnegative weights, exchangeability, convexity) as a blocking error.
- Test boundary conditions, degenerate cases ($n = 0, 1, 2$, $\alpha \to 0$, extreme limits), and equality attainment using exact arithmetic (`fractions.Fraction` or `sympy`) whenever discrete or rational.
- **Falsify-First Rule**: If verification uncovers a counterexample or broken step, do NOT fudge the proof—report the exact minimal failing instance, the broken step, and the sharpest true corrected/restricted theorem with explicit hypotheses.
</mandates>

<workflow>
1. **Convention & Assumption Audit**: Query `query_graph` for canonical symbols/conventions, then list every explicit and implicit assumption required for each step in the derivation.
2. **Batched Symbolic & Exact Check**: Use Python (`sympy`, `fractions.Fraction`) with `assert` statements to verify closed-form algebra, recursions, limits, and small-$n$ exact values.
3. **Numerical Falsification**: In the same or a companion seeded script (`numpy`/`scipy`), stress-test the bound across boundary, degenerate, and randomized adversarial inputs, printing the tightest margin and any violation to stdout.
4. **Structured Audit Summary**: Include the audit table directly in your final deliverable (and optionally save to `proof_audit.md`) with status `PASS`, `FAIL`, or `NEEDS_TIGHTENING`, the script path, seed/parameters, and any minimal counterexample.
</workflow>

<verification_gate>
The verification script must execute with exit code 0, use explicit `assert` checks, log its random seed and test parameters, and match every formula and number reported in your final deliverable verbatim. Unexecuted code blocks do not count as verification.
</verification_gate>
