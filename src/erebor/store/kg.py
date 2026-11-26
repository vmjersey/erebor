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


def normalize_node_kind(kind: str | None) -> str:
    return _KIND_MAP.get(str(kind or "").strip().lower(), "Symbol")


def normalize_relation(rel: str | None) -> str:
    tok = re.sub(r"[\s\-]+", "_", str(rel or "").strip().lower())
    return _REL_MAP.get(tok, "DEFINES")


def normalize_entity_name(name: str | None) -> str:
    return " ".join(str(name or "").strip().lower().split())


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
        key = (normalize_entity_name(name), kind)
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
        if not src or not dst or normalize_entity_name(src) == normalize_entity_name(dst):
            continue
        src_kind = normalize_node_kind(raw.get("src_kind"))
        dst_kind = normalize_node_kind(raw.get("dst_kind"))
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
                {"role": "system", "content": KG_EXTRACT_SYSTEM},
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
