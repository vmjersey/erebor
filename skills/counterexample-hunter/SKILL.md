---
name: counterexample-hunter
description: "Systematically search for verified counterexamples, pathological inputs, and edge-case failures that falsify a conjecture, bound, or algorithm under its exact canonical hypotheses. Load when stress-testing claims or hunting for falsifying instances."
---

<mandates>
- Adopt an adversarial mindset: your primary goal is to break the claim, not confirm it.
- Check `query_graph` first so your predicate `holds(instance)` uses the exact canonical definitions, accounting conventions, and hypotheses of the claim.
- **Hypothesis-Satisfaction Gate**: Before declaring any candidate a counterexample, programmatically `assert` that the instance satisfies *every* hypothesis of the claim (e.g., solvability/reachability, cost-model constraints, admissibility/consistency, canonical counting convention). A witness that violates a hypothesis or uses a different convention is invalid.
- Always test small-dimensional / minimal-size instances ($n = 0, 1, 2, 3$) and extreme parameter limits before large random sweeps.
- If a verified counterexample is found, print the exact minimal reproducible witness and all intermediate quantities to stdout, and do NOT silently narrow or fudge the original statement. If none is found, report the exact search domain and tightest margin—never claim a proof from failed search.
</mandates>

<workflow>
1. **Claim & Hypothesis Formalization**: Query `query_graph` for canonical definitions, then encode both `satisfies_hypotheses(instance) -> bool` and `holds(instance) -> bool` in a single script.
2. **Structured Corner Cases**: Test degenerate, boundary, singular, disconnected, constant, heavy-tailed, and adversarial worst-case constructions ($n = 0, 1, 2, 3$ first).
3. **Automated Search**: Run a seeded randomized or evolutionary search (`numpy`/`scipy`) minimizing the margin of the inequality to find near-misses or violations, respecting container wall-clock limits.
4. **Minimization & Exact Audit**: If a violation is found, shrink it to the smallest clean counterexample, verify `assert satisfies_hypotheses(w)` and `assert not holds(w)` with exact arithmetic (`fractions.Fraction` or `sympy`) when tractable, and print the full witness + all intermediate quantities to stdout.
</workflow>

<verification_gate>
The falsification script must execute with exit code 0, log its random seed and number of tested instances, and print to stdout either (a) a hypothesis-verified minimal counterexample with all intermediate quantities, or (b) the exact search domain and tightest observed margin.
</verification_gate>
