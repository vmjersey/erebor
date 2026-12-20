"""Pure parsing and sibling-reference rewriting utilities for orchestrator task decomposition."""
from __future__ import annotations

import re

from .config import DEFAULT_DIFFICULTY, TASK_DIFFICULTIES, normalize_difficulty

ALLOWED_AGENT_TYPES = frozenset({"research", "code", "planner", "reviewer", "synthesis", "extraction", "editor"})

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_DEPENDS_ON_RE = re.compile(r"depends_on\s*:\s*#?(?:[0-9][0-9#,\s\-–—]*|k\b)", re.IGNORECASE)
_CODE_EXEC_RE = re.compile(
    r"\b(?:"
    r"unit[- ]?tests?|pytest|sympy|numpy|scipy|pandas|matplotlib|scikit-learn|"
    r"grid[- ]?sweep|monte[- ]?carlo|"
    r"numerical\s+verif\w*|empirical\s+verif\w*|ks[- ]?test|p[- ]?value|"
    r"python\s+script|execute\s+the\s+script|"
    r"(?:run|execute|implement|write)\s+(?:a\s+|an\s+|the\s+)?(?:python\s+)?(?:script|simulation|experiment|benchmark|test)s?|"
    r"benchmark\s+(?:against|the|our|each|all|proposed|methods?)"
    r")\b|\b[A-Za-z0-9_]+\.py\b",
    re.IGNORECASE,
)


def strip_think_tags(text: str) -> str:
    """Strip `<think>...</think>` blocks emitted by reasoning models."""
    return _THINK_RE.sub("", text or "")


def extract_refs(text: str) -> set[int]:
    """Extract positive 1-based `#k` and `#a-#b` sibling references from `text`."""
    refs: set[int] = set()
    for a, b in re.findall(r"#(\d+)\s*[-–—]\s*#?(\d+)", text):
        lo, hi = int(a), int(b)
        if 1 <= lo <= hi <= 1000:
            refs.update(range(lo, hi + 1))
    for x in re.findall(r"#(\d+)\b", text):
        val = int(x)
        if val > 0:
            refs.add(val)
    return refs


def needs_code_execution(title: str, desc: str) -> bool:
    """True when a task clearly requires running Python code / empirical validation."""
    return bool(_CODE_EXEC_RE.search(f"{title} {desc}"))


def map_agent_type(tok: str, allowed: set[str] | frozenset[str] | None = None) -> str:
    norm = (tok or "").strip().lower()
    pool = allowed if allowed is not None else ALLOWED_AGENT_TYPES
    return norm if norm in pool else "research"


def unpack_item(item: tuple) -> tuple[str, str, str, set[int], str]:
    """Unpack either a 4-tuple (title, desc, atype, refs) or 5-tuple (..., difficulty)."""
    if len(item) >= 5:
        return item[0], item[1], item[2], item[3], normalize_difficulty(item[4])
    return item[0], item[1], item[2], item[3], DEFAULT_DIFFICULTY


def rewrite_batch_refs(desc: str, created: list[int | None]) -> str:
    """Replace 1-based intra-batch `#k` references in `desc` with their created task IDs."""
    if not desc or not created:
        return desc

    def _sub(m: re.Match) -> str:
        k = int(m.group(1))
        if 1 <= k <= len(created) and created[k - 1] is not None:
            return f"#{created[k - 1]}"
        return m.group(0)

    return re.sub(r"#(\d+)\b", _sub, desc)


def parse_decomposition_line(
    raw_line: str,
    *,
    allowed_types: set[str] | frozenset[str] | None = None,
    prior_count: int = 0,
) -> tuple[str, str, str, set[int], str] | None:
    """Parse one `TYPE | [DIFFICULTY |] TITLE | DESCRIPTION [| depends_on: ...]` line."""
    line = raw_line.strip().lstrip("-•*0123456789.)")
    if not line:
        return None
    refs: set[int] = set()
    m = _DEPENDS_ON_RE.search(line)
    if m:
        refs = extract_refs(m.group(0))
        line = line[: m.start()].rstrip().rstrip("|").rstrip()
    parts = [p.strip() for p in line.split("|") if p.strip()]
    if len(parts) < 3:
        return None
    raw_type = parts[0].strip("*_` ")
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_\-]{1,24}", raw_type):
        return None
    first_tok = raw_type.lower()
    second_tok = parts[1].strip("*_` ").lower()
    if second_tok in ("difficulty", "<difficulty>", "[difficulty]"):
        return None
    pool = allowed_types if allowed_types is not None else ALLOWED_AGENT_TYPES
    if len(parts) >= 4 and first_tok in TASK_DIFFICULTIES and second_tok in pool:
        # Handle models that swap the first two columns: `DIFFICULTY | TYPE | TITLE | DESCRIPTION`
        difficulty = first_tok
        raw_type = second_tok
        title = parts[2]
        desc = " | ".join(parts[3:]) or title
    elif len(parts) >= 4 and second_tok in TASK_DIFFICULTIES:
        difficulty = second_tok
        title = parts[2]
        desc = " | ".join(parts[3:]) or title
    else:
        difficulty = DEFAULT_DIFFICULTY
        title = parts[1]
        desc = " | ".join(parts[2:]) or title
    if title.strip().upper() in ("TITLE", "<TITLE>", "[TITLE]") or desc.strip().lower() in ("description", "desc", "<description>"):
        return None
    atype = map_agent_type(raw_type, allowed=allowed_types)
    if atype in ("research", "extraction", "reviewer", "editor") and "code" in pool and needs_code_execution(title, desc):
        atype = "code"
    refs |= extract_refs(desc)
    if not refs and prior_count > 0 and (atype in ("extraction", "reviewer", "editor") or "parent output" in desc.lower()):
        refs = set(range(1, prior_count + 1))
    return (title[:120], desc[:500], atype, refs, difficulty)


def parse_decomposition(
    answer: str,
    allowed_types: set[str] | frozenset[str] | None = None,
) -> list[tuple[str, str, str, set[int], str]]:
    """Parse an LLM decomposition response into a list of `(title, desc, agent_type, refs, difficulty)`."""
    out: list[tuple[str, str, str, set[int], str]] = []
    for raw in strip_think_tags(answer).splitlines():
        parsed = parse_decomposition_line(raw, allowed_types=allowed_types, prior_count=len(out))
        if parsed is not None:
            out.append(parsed)
    return out
