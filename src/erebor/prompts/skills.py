"""Built-in reusable agent skill prompt blocks (loaded via `skills = [...]`)."""

BUILTIN_SKILLS: dict[str, str] = {
    "proof_sanity_check": (
        "SKILL: Proof & Formula Sanity Check\n"
        "- Before submitting any inequality, recursion, conservation law, or bound, "
        "run 1-3 batched Python sanity scripts via `execute` (combining edge cases, grid sweeps, and "
        "assertions into one script using `fractions.Fraction`, `sympy`, or `numpy` rather than 15+ micro-runs).\n"
        "- Use explicit `assert` statements (e.g. normalization/conservation invariants hold, bound holds on every "
        "tested point, equality example attains the exact constant) so violations fail loudly instead of printing `False`.\n"
        "- FALSIFY-FIRST RULE: if your script finds a counterexample showing a requested lemma, unimodality claim, "
        "or unconditional bound is false as stated, DO NOT fudge the proof — report the exact counterexample, "
        "state the sharpest true corrected/restricted theorem with explicit hypotheses, and prove + verify it.\n"
        "- Explicitly check causality and information-leakage constraints: ensure no step depends on unobserved "
        "future or held-out data, and test degenerate/boundary edge cases.\n"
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
        "- Explicitly verify polarity, sign, and normalization conventions verbatim (e.g. upper vs lower tail, "
        "<= vs >= inequality direction, and exact normalization constants) against both `fetch_arxiv` and `query_graph`."
    ),
    "code_rigor_check": (
        "SKILL: Code Interface & Execution Rigor\n"
        "- Each `execute` call runs in a fresh, stateless Podman container (`cwd=/work`). Run a quick `pip list` on "
        "your first execute call to discover installed packages (e.g. numpy, scipy, sympy, pandas, scikit-learn) and "
        "use vectorized libraries when available.\n"
        "- Inspect parent artefacts FIRST: before importing or calling functions from `/work/parents/task-<pid>/`, "
        "call `read` on the parent file to verify exact function names, arguments, and return dict keys (never guess keys).\n"
        "- Never call `write` consecutively without running `execute` in between; start with a small sanity sweep "
        "so scripts stay fast and well within the container timeout.\n"
        "- Zero stubbing: never hardcode placeholder 0.0 values for requested metrics or terms; assert non-degenerate outputs.\n"
        "- Keep total stdout compact (< 2,500 chars) by printing clean summary tables and pass/fail assertions.\n"
        "- Always execute the EXACT final script you submit, never claim PASS if exit code != 0 or any assertion failed, "
        "and include BOTH the final Python code and verbatim stdout in your deliverable."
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
