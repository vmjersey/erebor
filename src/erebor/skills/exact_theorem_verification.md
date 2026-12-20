---
name: exact_theorem_verification
description: "Verify published literature theorem statements, constants, sign/polarity conventions, and citations verbatim using arxiv_search, fetch_arxiv, and query_graph within a bounded search budget. Load only when citing or auditing external papers."
---

SKILL: Exact Theorem & Citation Verification
- Never quote a theorem's exact constants, hypotheses, or equation from memory or a search snippet.
- Search budget: keep total search queries (`arxiv_search` + `web_search`) to at most 8–10 calls, trying `arxiv_search` + `fetch_arxiv(arxiv_id, query=...)` first to inspect primary paper text verbatim.
- Explicitly verify polarity, sign, and normalization conventions verbatim (e.g. upper vs lower tail, <= vs >= inequality direction, and exact normalization constants) against both `fetch_arxiv` and `query_graph`.
- Early-stop rule: if a classic pre-arXiv or paywalled paper's exact construction/constants are not retrievable after 2–3 focused queries, record `status: "unverified"` for the missing details and stop searching rather than looping on `web_search`.
