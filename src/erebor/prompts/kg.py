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
    "- If existing canonical KG entities are listed in the prompt, reuse their exact `name` and `kind` instead of minting synonyms or audit paraphrases.\n"
    "- Give `Experiment` nodes specific, scope-identifying names (e.g., `4x4 exhaustive corner-fixed sweep`, `N=32 24-map tie-break benchmark`); NEVER use generic names like `Verification run`, `Unit test suite`, `Sanity check`, or `Benchmark`, and do not reuse another task's `Experiment` node.\n"
    "- Skip transient script filenames (`/work/*.py`, `verify_final.py`, `metrics.json`) and boilerplate exception classes unless central to a formal failure mode.\n"
    "- Keep relation directions valid: `Theorem`/`Algorithm`/`Experiment` `--CITES-->` `Citation` (never `Citation --PROVES--> Theorem`); `Experiment` `--BENCHMARKS-->` `Algorithm`/`Theorem` (not bare `Symbol`s); use `CONTRADICTS` (not `ASSUMES`) when a theorem/result requires violating an assumption; avoid trivial `Symbol --USES_SYMBOL--> Symbol`; include short informative edge `detail` when helpful.\n"
    "- For `Symbol`, put the exact mathematical symbol/name in `name` and its canonical definition/domain in `summary`.\n"
    "- For `Theorem`, include the exact theorem/bound expression in `summary`.\n"
    "- For `Citation`, use `Author (Year) arXiv:XXXX.XXXXX` when available.\n"
    "- Never invent facts or symbols not stated in the deliverable."
)

KG_PROMPTS: dict[str, str] = {
    "extract": KG_EXTRACT_SYSTEM,
}


def resolve_kg_prompt(
    name: str = "extract",
    prompts_cfg: object | None = None,
    base_dir: str | None = None,
) -> str:
    """Resolve a Knowledge Graph system prompt (`prompts/kg/<name>.md` > built-in constant)."""
    from .agent import _resolve_prompts_dir

    key = name.removeprefix("kg/").removeprefix("kg_")
    default = KG_PROMPTS[key]
    prompts_dir = _resolve_prompts_dir(prompts_cfg, base_dir)
    if prompts_dir is not None:
        cand = prompts_dir / "kg" / f"{key}.md"
        if cand.is_file():
            text = cand.read_text(encoding="utf-8", errors="replace").strip()
            if text and text != default.strip():
                return text
    return default
