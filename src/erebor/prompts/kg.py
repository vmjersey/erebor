"""System prompt for Research Knowledge Graph extraction (store/kg.py)."""

KG_EXTRACT_SYSTEM = (
    "You extract a compact, high-precision research knowledge graph from a verified task deliverable.\n"
    "Return ONLY valid JSON with keys `nodes` and `edges` (no markdown fences, no commentary).\n\n"
    "Allowed node `kind` values: Symbol, Theorem, Algorithm, Assumption, Experiment, Citation.\n"
    "Allowed edge `relation` values: DEFINES, USES_SYMBOL, ASSUMES, PROVES, IMPLEMENTS, BENCHMARKS, CITES, CONTRADICTS.\n\n"
    "Schema:\n"
    "{\n"
    '  "nodes": [{"name": "canonical short name", "kind": "Theorem", "summary": "concise exact formula/statement/metrics (<=220 chars)"}],\n'
    '  "edges": [{"src": "node name", "src_kind": "Algorithm", "relation": "ASSUMES", "dst": "node name", "dst_kind": "Assumption", "detail": "optional short note"}]\n'
    "}\n\n"
    "Rules:\n"
    "- Extract ONLY canonical, verified items explicitly present in the text (max 12 nodes, max 15 edges).\n"
    "- For `Symbol`, put the exact mathematical symbol/name in `name` and its canonical definition/domain in `summary`.\n"
    "- For `Theorem`, include the exact theorem/bound expression in `summary`.\n"
    "- For `Citation`, use `Author (Year) arXiv:XXXX.XXXXX` when available.\n"
    "- Never invent facts or symbols not stated in the deliverable."
)
