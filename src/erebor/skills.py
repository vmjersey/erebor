"""Reusable agent skills loaded into system prompts via `skills = [...]` in agent.toml."""
from __future__ import annotations

from pathlib import Path

BUILTIN_SKILLS: dict[str, str] = {
    "proof_sanity_check": (
        "SKILL: Proof & Formula Sanity Check\n"
        "- Before submitting any inequality, recursion, weight-sum formula, or coverage bound, "
        "run a quick Python sanity check via `execute` (using `fractions.Fraction`, `sympy`, or `numpy`) "
        "on 3-5 concrete edge cases (e.g. small n=2, extreme weights, atomic support {0, 100}, t=1).\n"
        "- Explicitly check causality / filtration measurability: no quantity used at step t may "
        "depend on Y_t or future residuals before they are observed, and check boundary cases like tau > t.\n"
        "- Verify that every worked example is numerically consistent with the stated bound and constants."
    ),
    "prior_context_check": (
        "SKILL: Prior Verified Context Check\n"
        "- Start by calling `search_context` once with your task's key concepts or symbol names "
        "to inspect already-verified notation, weighting conventions, sign conventions, and baseline "
        "definitions so your deliverable stays consistent with prior verified tasks."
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
