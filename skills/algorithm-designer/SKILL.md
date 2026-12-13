---
name: algorithm-designer
description: "Turn an identified bottleneck into a formal, unambiguous algorithm specification with canonical notation, exact Python interfaces, invariants, boundary traces, and complexity bounds. Load when inventing or specifying a new method or theoretical construction."
---

<mandates>
- Check `query_graph` first so all symbols, cost models, and metric conventions match canonical definitions; never silently redefine an existing symbol or reuse a generator/algorithm name for a different variant.
- Specify exact inputs, outputs, types, shapes, preconditions (e.g., positive vs. nonnegative weights, admissibility/consistency, tie-breaking, duplicate/reopening handling), and degenerate edge-case behavior ($n = 0, 1, 2$, empty/disconnected inputs) so a downstream `code` agent can implement the method without guessing.
- State the concrete mechanism that differentiates the proposed algorithm from the closest prior-art baseline—never disguise a hyperparameter tweak as a new algorithm.
- Explicitly separate **proved** properties from **conjectured** or **empirical** claims, and list every assumption, invariant, and worst-case/expected time and space complexity bound.
</mandates>

<workflow>
1. **Canonical Grounding & Preconditions**: Query `query_graph` for canonical symbols/definitions, then state the formal objective, domain constraints, exact precondition table, and the bottleneck in prior art.
2. **Core Mechanism**: Present step-by-step pseudocode with numbered steps, explicit loop invariants, tie-breaking/duplicate rules, and termination conditions—no "TBD" or hand-waved subroutines.
3. **Contract Definition**: Define the exact Python function/class signature, parameter defaults, and return dictionary keys for downstream implementers.
4. **Boundary Trace & Sanity Check**: Trace (and, if `execute` is available, run a small Python sanity script on) minimal/degenerate cases ($n = 0, 1, 2$) and one adversarial corner case to confirm invariants and termination hold verbatim.
5. **Complexity & Trade-offs**: Derive time and space complexity per step, separate proved bounds from conjectures, and identify regimes where the method wins or loses against baselines.
</workflow>

<verification_gate>
Confirm the deliverable contains (1) canonical symbol/precondition alignment, (2) complete pseudocode with no "TBD" subroutines, (3) an explicit Python interface contract, (4) a verified $n = 1, 2$ / boundary-case trace, and (5) time/space complexity bounds with proved vs. conjectured claims clearly labeled.
</verification_gate>
