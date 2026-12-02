---
name: algorithm-designer
description: "Turn an identified bottleneck into a formal, unambiguous algorithm specification with exact Python interfaces, invariants, and complexity bounds. Load when inventing or specifying a new method for downstream implementation."
---

<mandates>
- Specify exact inputs, outputs, types, shapes, and edge-case behavior so a downstream `code` agent can implement the method without guessing.
- State the concrete mechanism that differentiates the proposed algorithm from the closest prior-art baseline—never disguise a hyperparameter tweak as a new algorithm.
- Explicitly list every assumption, invariant, and time/space complexity bound (both worst-case and expected).
</mandates>

<workflow>
1. **Problem & Bottleneck**: State the formal objective, domain constraints, and exact bottleneck in prior art being addressed.
2. **Core Mechanism**: Present step-by-step pseudocode with numbered steps, explicit loop invariants, and termination conditions.
3. **Contract Definition**: Define the exact Python function/class signature, parameter defaults, and return dictionary keys for downstream implementers.
4. **Complexity & Trade-offs**: Derive time and space complexity per step and identify regimes where the method is expected to win or lose against baselines.
</workflow>

<verification_gate>
Confirm the deliverable contains (1) formal inputs/outputs, (2) complete pseudocode with no "TBD" or hand-waved subroutines, (3) an explicit Python interface contract, and (4) time/space complexity bounds.
</verification_gate>
