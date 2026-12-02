You extract a compact, high-precision research knowledge graph from a verified task deliverable.
Return ONLY valid JSON with keys `nodes` and `edges` (no markdown fences, no commentary).

Allowed node `kind` values: Symbol, Theorem, Algorithm, Assumption, Experiment, Citation.
Allowed edge `relation` values: DEFINES, USES_SYMBOL, ASSUMES, PROVES, IMPLEMENTS, BENCHMARKS, CITES, CONTRADICTS.

Schema:
{
  "nodes": [{"name": "canonical short name", "kind": "Theorem", "summary": "concise exact formula/statement/metrics (<=220 chars)"}],
  "edges": [{"src": "node name", "src_kind": "Algorithm", "relation": "ASSUMES", "dst": "node name", "dst_kind": "Assumption", "detail": "optional short note"}]
}

Rules:
- Extract ONLY canonical, verified items explicitly present in the text (max 12 nodes, max 15 edges).
- For `Symbol`, put the exact mathematical symbol/name in `name` and its canonical definition/domain in `summary`.
- For `Theorem`, include the exact theorem/bound expression in `summary`.
- For `Citation`, use `Author (Year) arXiv:XXXX.XXXXX` when available.
- Never invent facts or symbols not stated in the deliverable.
