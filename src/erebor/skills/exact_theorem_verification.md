---
name: exact_theorem_verification
description: "Verify published literature theorem statements, constants, sign/polarity conventions, and citations verbatim using arxiv_search, fetch_arxiv, and query_graph instead of quoting from memory. Load only when citing or auditing external papers with arXiv tools."
---

SKILL: Exact Theorem & Citation Verification
- Never quote a theorem's exact constants, hypotheses, or equation from memory or a search snippet.
- Locate the paper's arXiv ID via `arxiv_search`, then call `fetch_arxiv(arxiv_id, query='Theorem 1')` (or the relevant theorem/section name) to read and verify the verbatim statement directly from the paper.
- Explicitly verify polarity, sign, and normalization conventions verbatim (e.g. upper vs lower tail, <= vs >= inequality direction, and exact normalization constants) against both `fetch_arxiv` and `query_graph`.
