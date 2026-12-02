---
name: math-verifier
description: Audit mathematical derivations, inequalities, and theoretical bounds using symbolic and numerical stress tests. Load whenever an agent proposes a proof, bound, or algorithm update.
---

<mandates>
- Do NOT validate a derivation by reading it alone; write and execute a verification script.
- Test boundary conditions, degenerate cases (e.g., $n=1$, $\alpha \to 0$, variance $\to \infty$), and adversarial inputs.
- Flag any unstated assumption (e.g., exchangeability, i.i.d., convexity, bounded support) as a blocking error.
</mandates>

<workflow>
1. **Assumption Audit**: List every explicit and implicit assumption required for each step in the derivation.
2. **Symbolic Check**: Use Python (`sympy`) to verify algebraic manipulations, gradients, or limits where tractable.
3. **Numerical Falsification**: Write a quick Monte Carlo or grid-search script (`numpy`/`scipy`) to try to violate the proposed bound or inequality.
4. **Report**: Write results to `artifacts/proof_audit.md` with status `PASS`, `FAIL`, or `NEEDS_TIGHTENING`, including the exact script path and failing counterexample if found.
</workflow>

<verification_gate>
The verification script must execute with exit code 0 and log its random seed and test parameters. Unexecuted code blocks do not count as verification.
</verification_gate>
