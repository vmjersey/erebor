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
        "(or the relevant theorem/section name) to read and verify the verbatim statement directly from the paper.\n"
        "- Explicitly verify polarity and symbol conventions verbatim (e.g. alpha = miscoverage vs 1-alpha = coverage, "
        "<= vs >= inequality direction, and exact normalization constants) against both `fetch_arxiv` and `query_graph`."
    ),
    "code_rigor_check": (
        "SKILL: Code Interface & Execution Rigor\n"
        "- Inspect parent artefacts FIRST: before importing or calling functions from `/work/parents/task-<pid>/`, "
        "call `read` on the parent file to verify exact function names, arguments, and return dict keys (never guess keys).\n"
        "- Zero stubbing: never hardcode placeholder 0.0 values for requested metrics or terms; assert non-degenerate outputs.\n"
        "- Keep total stdout compact (< 2,500 chars) by suppressing per-trial spam and printing only the clean summary "
        "table and pass/fail assertions so nothing is truncated from the verification log.\n"
        "- Never claim PASS if exit code != 0 or any assertion failed; report verbatim numbers from your final `execute` run."
    ),
    "adversarial_boundary_audit": (
        "SKILL: Adversarial Boundary Audit\n"
        "Before finalizing any proof, bound, or algorithm specification, test all five boundary checks:\n"
        "1. Degenerate & extreme inputs: test boundary/constant/zero/max-value inputs (catches clipping, division-by-zero, or slack errors).\n"
        "2. Base case & causality: check minimal size (e.g. n=0 or n=1) and verify no step peeks at unobserved future information.\n"
        "3. Sign, direction & monotonicity: verify inequality directions, update signs, and stability under adversarial or worst-case inputs.\n"
        "4. Invariants & constraints: verify domain/normalization/conservation constraints survive every transformation and test discontinuous or discrete cases.\n"
        "5. Term-by-term scaling: verify every parameter and asymptotic factor in the final bound matches both the derivation and numerical sanity checks."
    ),
}


def load_skills(skill_refs: list, base_dir: str | Path | None = None) -> str:
    """Resolve built-in skill names, inline skill dicts (`{name, content}`), or markdown file paths into a prompt block."""
    if not skill_refs:
        return ""
    blocks: list[str] = []
    seen: set[str] = set()
    base = Path(base_dir) if base_dir else None
    for raw in skill_refs:
        if isinstance(raw, dict):
            key = str(raw.get("name") or "").strip() or str(hash(raw.get("content") or ""))
            text = str(raw.get("content") or "").strip()
            if text and key not in seen:
                seen.add(key)
                blocks.append(text)
            continue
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
