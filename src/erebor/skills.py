"""Reusable agent skills loaded into system prompts via `skills = [...]` in agent.toml."""
from __future__ import annotations

from pathlib import Path

BUILTIN_SKILLS: dict[str, str] = {
    "proof_sanity_check": (
        "SKILL: Proof & Formula Sanity Check\n"
        "- Before submitting any inequality, recursion, weight-sum formula, or coverage bound, "
        "run 1-3 batched Python sanity scripts via `execute` (combining edge cases, grid sweeps, and "
        "assertions into one script using `fractions.Fraction`, `sympy`, or `numpy` rather than 15+ micro-runs).\n"
        "- Use explicit `assert` statements (e.g. probability/histogram weights sum to 1, bound holds on every "
        "tested point, equality example attains the exact constant) so violations fail loudly instead of printing `False`.\n"
        "- FALSIFY-FIRST RULE: if your script finds a counterexample showing a requested lemma, unimodality claim, "
        "or unconditional bound is false as stated, DO NOT fudge the proof — report the exact counterexample, "
        "state the sharpest true corrected/restricted theorem with explicit hypotheses, and prove + verify it.\n"
        "- Explicitly check causality / filtration measurability: no quantity used at step t may "
        "depend on Y_t or future residuals before they are observed, and check boundary cases like tau > t.\n"
        "- Never submit a deliverable or table that contradicts your last `execute` stdout."
    ),
    "prior_context_check": (
        "SKILL: Prior Verified Context Check\n"
        "- Start by calling `query_graph` (e.g. `query_graph(kind='Symbol')` or with key theorem/algorithm names) "
        "to inspect canonical symbols, assumptions, theorem bounds, and function contracts already verified by prior tasks.\n"
        "- Also call `search_context` once with your task's key concepts to retrieve relevant prose excerpts "
        "so your notation, sign conventions, and baseline definitions stay strictly consistent."
    ),
    "exact_theorem_verification": (
        "SKILL: Exact Theorem & Citation Verification\n"
        "- Never quote a theorem's exact constants, hypotheses, or equation from memory or a search snippet.\n"
        "- Locate the paper's arXiv ID via `arxiv_search`, then call `fetch_arxiv(arxiv_id, query='Theorem 1')` "
        "(or the relevant theorem/section name) to read and verify the verbatim statement directly from the paper."
    ),
}


def load_skills(skill_refs: list[str], base_dir: str | Path | None = None) -> str:
    """Resolve built-in skill names or markdown file paths into a prompt block."""
    if not skill_refs:
        return ""
    blocks: list[str] = []
    seen: set[str] = set()
    base = Path(base_dir) if base_dir else None
    for raw in skill_refs:
        ref = str(raw or "").strip()
        if not ref or ref in seen:
            continue
        seen.add(ref)
        if ref in BUILTIN_SKILLS:
            blocks.append(BUILTIN_SKILLS[ref])
            continue
        p = Path(ref)
        if not p.is_absolute() and base is not None:
            p = base / p
        if p.is_file():
            text = p.read_text(encoding="utf-8", errors="replace").strip()
            if text:
                blocks.append(text)
    return "\n\n".join(blocks)
