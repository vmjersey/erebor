---
name: counterexample-hunter
description: "Systematically search for counterexamples, pathological inputs, and edge-case failures that falsify a conjecture, bound, or algorithm before investing in a full proof. Load when stress-testing claims or hunting for falsifying instances."
---

<mandates>
- Adopt an adversarial mindset: your primary goal is to break the claim, not confirm it.
- Always test small-dimensional / minimal-size instances ($n = 0, 1, 2, 3$) and extreme parameter limits before large random sweeps.
- If a counterexample is found, report the exact minimal reproducible instance and do NOT silently narrow or fudge the original statement.
</mandates>

<workflow>
1. **Claim Formalization**: Rewrite the conjecture, inequality, or algorithm invariant as a deterministic boolean predicate `holds(instance) -> bool`.
2. **Structured Corner Cases**: Test degenerate, boundary, singular, disconnected, constant, heavy-tailed, and adversarial worst-case constructions.
3. **Automated Search**: Run a seeded randomized or evolutionary search (`numpy`/`scipy`) minimizing the margin of the inequality to find near-misses or violations.
4. **Minimization**: If a violation is found, shrink it to the smallest clean counterexample and verify it with exact arithmetic (`fractions.Fraction` or `sympy`) when possible.
</workflow>

<verification_gate>
The falsification script must execute with exit code 0, log its random seed and number of tested instances, and report either a verified minimal counterexample or the exact search domain and tightest observed margin.
</verification_gate>
