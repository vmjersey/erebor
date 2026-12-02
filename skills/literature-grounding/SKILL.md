---
name: literature-grounding
description: Retrieve primary sources, extract verifiable claims, and enforce strict citation hygiene. Load when conducting literature reviews, checking prior art, or grounding technical assertions.
---

<mandates>
- NEVER fabricate a DOI, arXiv ID, author list, or publication year.
- Every factual claim extracted must map to a verbatim quote or exact equation/section number from a retrieved document.
- If a search returns no supporting evidence, explicitly record `status: "unverified"` rather than extrapolating from parametric memory.
</mandates>

<workflow>
1. **Query Decomposition**: Break the research question into 2–4 targeted search queries (exact terms, synonyms, and key authors).
2. **Retrieval**: Execute queries against available search/index tools. Prioritize primary papers over blog posts or secondary summaries.
3. **Extraction**: For each relevant source, extract:
   - Canonical identifier (arXiv ID, DOI, or local index ID)
   - Core theorem, method, or empirical finding
   - Explicit assumptions and failure modes
4. **Artifact Write**: Save structured records to `artifacts/evidence_map.json`.
</workflow>

<verification_gate>
Before exiting this skill, confirm every entry in `artifacts/evidence_map.json` contains a valid source identifier returned by a tool call in the current session. Drop any entry that fails this check.
</verification_gate>
