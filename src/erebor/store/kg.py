"""Typed Research Knowledge Graph extraction helpers.

Populates `kg_nodes` and `kg_edges` in SQLite when a task reaches `verified`.
Uses a tight, research-oriented ontology so agents can query canonical symbols,
theorems, assumptions, algorithms, experiments, and citations with high precision.
"""
from __future__ import annotations

import json
import re
from typing import Any

from ..logging import get_logger
from ..prompts.kg import resolve_kg_prompt

log = get_logger()

KG_NODE_KINDS: tuple[str, ...] = (
    "Symbol",
    "Theorem",
    "Algorithm",
    "Assumption",
    "Experiment",
    "Citation",
)

KG_RELATIONS: tuple[str, ...] = (
    "DEFINES",
    "USES_SYMBOL",
    "ASSUMES",
    "PROVES",
    "IMPLEMENTS",
    "BENCHMARKS",
    "CITES",
    "CONTRADICTS",
)

_KIND_MAP = {k.lower(): k for k in KG_NODE_KINDS}
_REL_MAP = {r.lower(): r for r in KG_RELATIONS}


def normalize_node_kind(kind: str | None) -> str:
    return _KIND_MAP.get(str(kind or "").strip().lower(), "Symbol")


def normalize_relation(rel: str | None) -> str:
    tok = re.sub(r"[\s\-]+", "_", str(rel or "").strip().lower())
    return _REL_MAP.get(tok, "DEFINES")


_GREEK_TO_ASCII: dict[str, str] = {
    "α": "alpha",
    "β": "beta",
    "γ": "gamma",
    "δ": "delta",
    "ε": "epsilon",
    "ϵ": "epsilon",
    "ζ": "zeta",
    "η": "eta",
    "θ": "theta",
    "ϑ": "theta",
    "ι": "iota",
    "κ": "kappa",
    "λ": "lambda",
    "μ": "mu",
    "ν": "nu",
    "ξ": "xi",
    "π": "pi",
    "ρ": "rho",
    "ϱ": "rho",
    "σ": "sigma",
    "ς": "sigma",
    "τ": "tau",
    "υ": "upsilon",
    "φ": "phi",
    "ϕ": "phi",
    "χ": "chi",
    "ψ": "psi",
    "ω": "omega",
}
_ARXIV_ID_RE = re.compile(r"(?:arxiv\s*:\s*)(\d{4}\.\d{4,5})(?:v\d+)?", re.IGNORECASE)
_DOI_RE = re.compile(r"\b(10\.\d{4,9}/[^\s,;)\]]+)", re.IGNORECASE)


def normalize_entity_name(name: str | None, kind: str | None = None) -> str:
    """Canonicalize an entity name for KG deduplication.

    - Citations containing an arXiv ID or DOI normalize to `arxiv:<id>` / `doi:<id>`.
    - Symbols unify Greek Unicode, LaTeX (`\\alpha`, `$α$`), and ASCII aliases (`alpha`).
    - Multi-word concepts unify CamelCase, snake_case, kebab-case, and minor punctuation.
    """
    raw = " ".join(str(name or "").strip().split())
    if not raw:
        return ""
    k = normalize_node_kind(kind) if kind else ""

    if k == "Citation":
        m = _ARXIV_ID_RE.search(raw)
        if m:
            return f"arxiv:{m.group(1).lower()}"
        dm = _DOI_RE.search(raw)
        if dm:
            return f"doi:{dm.group(1).rstrip('.').lower()}"

    # Strip surrounding LaTeX math delimiters ($...$) and leading backslash (\alpha -> alpha)
    cleaned = raw.strip("$").strip()
    if cleaned.startswith("\\") and len(cleaned) > 1 and cleaned[1:].isalpha():
        cleaned = cleaned[1:]

    # Map standalone Greek letters (or Greek prefix before _/^ like α_t -> alpha_t)
    if k in ("Symbol", ""):
        if len(cleaned) == 1 and cleaned.lower() in _GREEK_TO_ASCII:
            return _GREEK_TO_ASCII[cleaned.lower()]
        if len(cleaned) >= 2 and cleaned[0].lower() in _GREEK_TO_ASCII and cleaned[1] in ("_", "^"):
            return _GREEK_TO_ASCII[cleaned[0].lower()] + cleaned[1:].lower()

    if k == "Symbol":
        return " ".join(cleaned.lower().split())

    # Multi-word / concept normalization: split CamelCase, replace _ / - with spaces, strip outer punct
    split_camel = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", cleaned)
    de_sep = re.sub(r"[_\-]+", " ", split_camel)
    de_punct = re.sub(r"[().,;:]+", " ", de_sep)
    return " ".join(de_punct.lower().split())


def _parse_json_object(raw: str) -> dict[str, Any]:
    text = (raw or "").strip()
    if not text:
        return {}
    # Strip optional markdown code fences
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if m:
        text = m.group(1)
    else:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end > start:
            text = text[start : end + 1]
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else {}
    except Exception:  # noqa: BLE001
        return {}


def _sanitize_payload(data: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    nodes_out: list[dict[str, Any]] = []
    edges_out: list[dict[str, Any]] = []
    seen_nodes: set[tuple[str, str]] = set()

    for raw in (data.get("nodes") or [])[:20]:
        if not isinstance(raw, dict):
            continue
        name = " ".join(str(raw.get("name") or "").split())[:120]
        if not name:
            continue
        kind = normalize_node_kind(raw.get("kind"))
        key = (normalize_entity_name(name, kind=kind), kind)
        if key in seen_nodes:
            continue
        seen_nodes.add(key)
        summary = " ".join(str(raw.get("summary") or "").split())[:300]
        meta = raw.get("metadata") if isinstance(raw.get("metadata"), dict) else {}
        nodes_out.append({"name": name, "kind": kind, "summary": summary, "metadata": meta})

    for raw in (data.get("edges") or [])[:25]:
        if not isinstance(raw, dict):
            continue
        src = " ".join(str(raw.get("src") or "").split())[:120]
        dst = " ".join(str(raw.get("dst") or "").split())[:120]
        src_kind = normalize_node_kind(raw.get("src_kind"))
        dst_kind = normalize_node_kind(raw.get("dst_kind"))
        if not src or not dst or (
            normalize_entity_name(src, kind=src_kind) == normalize_entity_name(dst, kind=dst_kind)
            and src_kind == dst_kind
        ):
            continue
        rel = normalize_relation(raw.get("relation"))
        detail = " ".join(str(raw.get("detail") or "").split())[:180]
        edges_out.append(
            {
                "src": src,
                "src_kind": src_kind,
                "relation": rel,
                "dst": dst,
                "dst_kind": dst_kind,
                "detail": detail,
            }
        )

    return {"nodes": nodes_out, "edges": edges_out}


def _heuristic_extract(title: str, result: str) -> dict[str, list[dict[str, Any]]]:
    """Deterministic lightweight fallback when no LLM is configured (extracts arXiv citations)."""
    nodes: list[dict[str, Any]] = []
    seen: set[str] = set()
    for m in re.finditer(r"arXiv:(\d{4}\.\d{4,5}(?:v\d+)?)", f"{title}\n{result}", re.IGNORECASE):
        aid = m.group(1)
        if aid in seen:
            continue
        seen.add(aid)
        nodes.append(
            {
                "name": f"arXiv:{aid}",
                "kind": "Citation",
                "summary": f"Cited in verified task: {title[:160]}",
                "metadata": {"arxiv_id": aid},
            }
        )
    return {"nodes": nodes[:10], "edges": []}


def extract_kg_from_task(
    title: str,
    description: str,
    result: str,
    llm: Any = None,
) -> dict[str, list[dict[str, Any]]]:
    """Extract typed KG nodes & edges from a verified task deliverable.

    Never raises: returns an empty or heuristic payload on LLM/parse failure so
    KG ingestion never blocks task verification.
    """
    body = (result or "").strip()
    if not body:
        return {"nodes": [], "edges": []}
    if llm is None:
        return _heuristic_extract(title, body)
    prompt = (
        f"Task title: {title}\n"
        f"Task goal: {(description or '')[:500]}\n\n"
        f"Verified deliverable:\n{body[:6000]}"
    )
    try:
        raw = llm.chat(
            [
                {"role": "system", "content": resolve_kg_prompt("extract")},
                {"role": "user", "content": prompt},
            ],
            temperature=0.0,
        )
        parsed = _parse_json_object(raw)
        sanitized = _sanitize_payload(parsed)
        if sanitized["nodes"] or sanitized["edges"]:
            return sanitized
    except Exception as exc:  # noqa: BLE001
        log.warning("kg extraction failed (%s); falling back to heuristic", type(exc).__name__)
    return _heuristic_extract(title, body)


def format_kg_payload(
    res: Any,
    *,
    compact: bool = False,
    max_chars: int = 4000,
    max_edges_per_node: int = 6,
    limit: int | None = None,
) -> str:
    """Format a `query_graph` payload into bounded markdown bullets.

    When `compact=True` (used by orchestrator prompts), renders one bullet per node with
    inline outgoing relations and returns `""` when no nodes match. Otherwise renders a
    detailed header + 1-hop incoming/outgoing edge listing for agent tool output.
    """
    if not isinstance(res, dict):
        return "" if compact else json.dumps(res, default=str)[:max_chars]
    nodes = res.get("nodes") or []
    if limit is not None:
        nodes = nodes[:limit]
    if compact:
        if not nodes:
            return ""
        lines: list[str] = []
        for n in nodes:
            if not isinstance(n, dict):
                continue
            kind = n.get("kind") or "Entity"
            name = n.get("name") or ""
            summ = (n.get("summary") or "")[:160]
            rels = [
                f"{e.get('relation')}->{e.get('target')}"
                for e in (n.get("outgoing") or [])[:max_edges_per_node]
                if e.get("target")
            ]
            rel_txt = f" [{'; '.join(rels)}]" if rels else ""
            lines.append(f"- [{kind}] {name}: {summ}{rel_txt}")
        return "\n".join(lines)[:max_chars]

    stats = res.get("stats") or {}
    if not nodes:
        return f"KG ({stats.get('nodes', 0)} nodes, {stats.get('edges', 0)} edges): no matching entities."
    lines = [
        f"KG ({stats.get('nodes', len(nodes))} nodes, {stats.get('edges', 0)} edges; {len(nodes)} matched):"
    ]
    used = len(lines[0]) + 1
    shown = 0
    for n in nodes:
        if not isinstance(n, dict):
            continue
        tid = n.get("source_task_id")
        src_tag = f" [task #{tid}]" if tid else ""
        summ = (n.get("summary") or "").strip()
        head = f"- [{n.get('kind', '?')}] {n.get('name', '?')}{src_tag}" + (f": {summ}" if summ else "")
        block = [head]
        out_edges = n.get("outgoing") or []
        in_edges = n.get("incoming") or []
        for e in out_edges[:max_edges_per_node]:
            det = f" ({e['detail'][:60]})" if e.get("detail") else ""
            block.append(f"    -> {e.get('relation')} [{e.get('target_kind', '')}] {e.get('target')}{det}")
        if len(out_edges) > max_edges_per_node:
            block.append(f"    -> (+{len(out_edges) - max_edges_per_node} more outgoing)")
        for e in in_edges[:max_edges_per_node]:
            block.append(f"    <- {e.get('relation')} [{e.get('source_kind', '')}] {e.get('source')}")
        if len(in_edges) > max_edges_per_node:
            block.append(f"    <- (+{len(in_edges) - max_edges_per_node} more incoming)")
        chunk = "\n".join(block)
        if shown > 0 and used + len(chunk) + 40 > max_chars:
            lines.append(f"... (+{len(nodes) - shown} more matched nodes)")
            break
        lines.append(chunk)
        used += len(chunk) + 1
        shown += 1
    return "\n".join(lines)[:max_chars]
