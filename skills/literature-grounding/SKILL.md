---
name: literature-grounding
description: "Retrieve primary sources, extract verifiable claims, and enforce strict citation hygiene within a bounded search budget. Load when conducting literature reviews or grounding citations (skip when `exact_theorem_verification` is already active and sufficient)."
---

<mandates>
- NEVER fabricate a DOI, arXiv ID, author list, or publication year.
- **Search Budget & Early-Stop Rule**: Use `arxiv_search` + `fetch_arxiv` first; keep total search queries (`arxiv_search` + `web_search`) to **at most 8–10 queries** and fetch only primary papers. If a classic pre-arXiv or paywalled paper's exact construction/constants are not retrievable after 2–3 focused queries, record `status: "unverified"` for the missing details and stop searching — never exhaust tool turns looping on `web_search`.
- Every factual claim extracted must map to a verbatim quote or exact equation/section number from a retrieved document.
</mandates>

<workflow>
1. **Query Decomposition**: Formulate 2–4 targeted search queries (exact terms, synonyms, and key authors).
2. **Bounded Retrieval**: Run `arxiv_search` / `fetch_arxiv` first, using `web_search` sparingly for non-arXiv sources within the 8–10 query cap.
3. **Extraction**: For each verified source, record its canonical identifier (arXiv ID, DOI, or URL), core theorem/method/finding, and explicit assumptions or unverified gaps.
4. **Deliverable / Optional Artifact**: Present the structured table directly in your deliverable (only write `artifacts/evidence_map.json` when structured JSON output is explicitly requested).
</workflow>

<verification_gate>
Before exiting this skill, confirm every cited source identifier and equation/parameter came from a tool output in the current session, and any unretrievable classic-paper details are explicitly marked `unverified`.
</verification_gate>
