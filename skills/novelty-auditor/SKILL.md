---
name: novelty-auditor
description: "Critically audit whether a proposed method, proof, or construction is genuinely novel versus an incremental tweak or reinvention of classical prior art. Load when reviewing proposed algorithms or novelty claims."
---

<mandates>
- Never accept a novelty claim at face value; compare the proposal mechanism-by-mechanism against the 2-3 closest classical and recent baselines.
- Clearly distinguish genuine algorithmic/theoretical novelty from notation changes, minor hyperparameter variations, or standard textbook results.
- Explicitly state both regimes where the proposed method improves on baselines and regimes where it degrades or offers no advantage.
</mandates>

<workflow>
1. **Baseline Retrieval**: Identify the 2-3 closest prior methods using `search_context`, `query_graph`, and (if available) `arxiv_search` / `web_search`.
2. **Mechanism Diff**: Build a structured comparison table across core mechanism, required assumptions, asymptotic complexity, and known failure modes.
3. **Falsifiable Prediction**: State at least one concrete regime or benchmark condition where the proposal must outperform the closest baseline if the novelty claim holds.
4. **Verdict**: Assign `NOVEL`, `INCREMENTAL`, or `REINVENTION` with exact evidence justifying the rating.
</workflow>

<verification_gate>
Confirm the audit includes a side-by-side comparison table against named, dated prior art, at least one concrete failure mode of the proposal, and an explicit verdict (`NOVEL`, `INCREMENTAL`, or `REINVENTION`).
</verification_gate>
