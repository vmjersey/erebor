---
name: synthesis-reconciler
description: "Unify notation, resolve conflicting claims across parent tasks, and eliminate internal task scaffolding when combining verified findings into a coherent report or section. Load during synthesis, editing, or cross-task integration."
---

<mandates>
- Query `query_graph` first to establish a single canonical symbol table; never let the same symbol mean two different quantities across sections.
- Explicitly reconcile any numerical, definitional, or assumption discrepancies between parent tasks instead of silently papering over them.
- Strip all internal workflow artifacts (e.g. `Task #12`, `[orchestrator note: ...]`, `Success criterion:`, raw debug logs) from the final prose.
</mandates>

<workflow>
1. **Symbol Inventory**: Call `query_graph` and inspect parent results to build a canonical glossary of symbols, domains, and sign conventions.
2. **Consistency Audit**: Cross-check all numbers, bounds, and baseline names across parent tasks; flag and resolve every mismatch with explicit justification.
3. **Structured Integration**: Organize the combined narrative logically (Problem -> Prior Art -> Proposed Contributions -> Evidence -> Limitations) with no redundant repetition.
4. **Cleanliness Pass**: Verify all references have real identifiers from verified tasks and zero internal task IDs or prompt scaffolding remain.
</workflow>

<verification_gate>
Confirm the synthesized output has (1) consistent notation matching `query_graph`, (2) zero unresolved contradictions between cited numbers/claims, and (3) zero leaked internal task IDs or prompt scaffolding.
</verification_gate>
