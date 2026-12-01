"""OpenAI function-calling schemas and tool dispatcher for the paper-authoring agent."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

from ..logging import get_logger
from ..tools.arxiv import run_arxiv_search as _default_arxiv_search
from ..tools.web_search import run_web_search as _default_web_search
from .manuscript import _clean_scaffolding

if TYPE_CHECKING:
    from .loop import PaperAgentLoop

log = get_logger()


PAPER_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "set_outline",
            "description": "Plan or update the research paper's title, abstract, and ordered section headings.",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string", "description": "Scholarly title of the research paper."},
                    "abstract": {"type": "string", "description": "150-250 word executive abstract."},
                    "sections": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Ordered list of section headings for the paper.",
                    },
                },
                "required": ["title", "abstract", "sections"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_section",
            "description": "Draft or revise a specific section of the research paper by heading.",
            "parameters": {
                "type": "object",
                "properties": {
                    "heading": {"type": "string", "description": "Section heading (matching the outline or a new section)."},
                    "content": {
                        "type": "string",
                        "description": "Full Markdown body for this section, preserving equations, tables, and code blocks.",
                    },
                },
                "required": ["heading", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "set_references",
            "description": "Set or update the deduplicated bibliography / reference list for the paper.",
            "parameters": {
                "type": "object",
                "properties": {
                    "references": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "List of formatted academic citation strings.",
                    },
                },
                "required": ["references"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_manuscript",
            "description": "Read the current assembled manuscript and check which outline sections are drafted or pending.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_verified_tasks",
            "description": "List all verified tasks and report sections from the research run with IDs, titles, and previews.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_task_result",
            "description": "Read the full verified finding and artefact list for a task ID or report section ID.",
            "parameters": {
                "type": "object",
                "properties": {
                    "task_id": {"type": "integer", "description": "Numeric task ID or section ID to inspect."},
                },
                "required": ["task_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_artefact",
            "description": "Read a specific artefact file saved by a task (e.g., code, tables, or markdown notes).",
            "parameters": {
                "type": "object",
                "properties": {
                    "task_id": {"type": "integer", "description": "Numeric task ID."},
                    "name": {"type": "string", "description": "Artefact filename (e.g. 'result.md', 'main.py')."},
                },
                "required": ["task_id", "name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_context",
            "description": "Semantic and keyword search across all verified task findings and report sections.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query (topic, theorem, author, or concept)."},
                    "k": {"type": "integer", "description": "Max results to return (default 5)."},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_graph",
            "description": (
                "Query the verified Research Knowledge Graph for canonical symbols, theorems, assumptions, "
                "algorithms, experiments, citations, and their 1-hop typed relations."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Optional keyword/symbol filter."},
                    "kind": {"type": "string", "description": "Optional kind: Symbol, Theorem, Algorithm, Assumption, Experiment, Citation."},
                    "limit": {"type": "integer", "description": "Max entities to return (default 20)."},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_report_section",
            "description": "Search and read sections from the final report matching a heading or topic keyword.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Heading substring or keyword to match."},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "arxiv_search",
            "description": "Search arXiv for papers to verify or complete bibliographic metadata (authors, year, arXiv ID, abstract).",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "arXiv search query."},
                    "max_results": {"type": "integer", "description": "Maximum results (default 5)."},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the web to verify bibliographic metadata or mathematical references.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Web search query."},
                    "max_results": {"type": "integer", "description": "Maximum results (default 5)."},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "audit_manuscript",
            "description": "Audit the current manuscript against source tasks for completeness, leaked prompt scaffolding, and citation validity.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "finalize_paper",
            "description": "Finalize the research paper once all sections are drafted, audited, and revised.",
            "parameters": {
                "type": "object",
                "properties": {
                    "summary_note": {"type": "string", "description": "Brief summary of final verification status."},
                },
            },
        },
    },
]


class PaperToolDispatcher:
    """Dispatches paper-agent tool calls against a ``PaperAgentLoop`` instance."""

    def __init__(self, loop: PaperAgentLoop) -> None:
        self._loop = loop

    def _tool_set_outline(self, args: dict[str, Any]) -> str:
        loop = self._loop
        out = loop.manuscript.set_outline(
            title=str(args.get("title") or ""),
            abstract=str(args.get("abstract") or ""),
            sections=list(args.get("sections") or []),
        )
        loop._emit(
            "set_outline",
            f"Title: '{loop.manuscript.title}' ({len(loop.manuscript.outline)} sections)",
            push_manuscript=True,
        )
        return out

    def _tool_write_section(self, args: dict[str, Any]) -> str:
        loop = self._loop
        heading = str(args.get("heading") or "")
        content = str(args.get("content") or "")
        out = loop.manuscript.write_section(heading=heading, content=content)
        loop._emit(
            "write_section",
            f"Drafted section '{heading}' ({len(content)} chars, {len(loop.manuscript.sections)}/{len(loop.manuscript.outline)} done)",
            push_manuscript=True,
        )
        return out

    def _tool_set_references(self, args: dict[str, Any]) -> str:
        loop = self._loop
        out = loop.manuscript.set_references(list(args.get("references") or []))
        loop._emit(
            "set_references",
            f"Compiled {len(loop.manuscript.references)} bibliography references",
            push_manuscript=True,
        )
        return out

    def _tool_read_manuscript(self, _args: dict[str, Any]) -> str:
        loop = self._loop
        rendered = loop.manuscript.render()
        pending = loop.manuscript.pending_sections()
        loop._emit("read_manuscript", f"Inspected manuscript ({len(rendered)} chars, {len(pending)} pending)")
        return json.dumps(
            {
                "title": loop.manuscript.title,
                "drafted_sections": list(loop.manuscript.sections.keys()),
                "pending_sections": pending,
                "reference_count": len(loop.manuscript.references),
                "audited": loop.manuscript.audited,
                "manuscript_markdown": rendered,
            }
        )

    def _tool_list_verified_tasks(self, _args: dict[str, Any]) -> str:
        loop = self._loop
        tasks = loop._verified_tasks_list()
        summary = [{"id": t["id"], "title": t["title"], "priority": t["priority"], "preview": t["preview"]} for t in tasks]
        loop._emit("list_verified_tasks", f"Listed {len(summary)} verified tasks/sections")
        return json.dumps({"count": len(summary), "tasks": summary, "extracted_references": loop.source_refs[:20]})

    def _tool_read_task_result(self, args: dict[str, Any]) -> str:
        loop = self._loop
        tid = int(args.get("task_id") or 0)
        if loop.store is not None:
            detail = loop.store.task_detail(tid)
            if detail and detail.get("task"):
                t_dict = detail["task"]
                arts = [a["name"] for a in (detail.get("artefacts") or [])]
                loop._emit("read_task_result", f"Read task #{tid} '{t_dict.get('title')}'")
                return json.dumps(
                    {
                        "id": tid,
                        "title": t_dict.get("title"),
                        "result": _clean_scaffolding(t_dict.get("result") or ""),
                        "artefacts": arts,
                    }
                )
        for t in loop._verified_tasks_list():
            if t["id"] == tid:
                loop._emit("read_task_result", f"Read section #{tid} '{t['title']}'")
                return json.dumps({"id": tid, "title": t["title"], "result": t["result"], "artefacts": []})
        return json.dumps({"error": f"No task or section found with id={tid}"})

    def _tool_read_artefact(self, args: dict[str, Any]) -> str:
        loop = self._loop
        tid = int(args.get("task_id") or 0)
        aname = str(args.get("name") or "").strip()
        loop._emit("read_artefact", f"Reading artefact '{aname}' for task #{tid}")
        if loop.store is not None:
            for a in loop.store.get_artefacts(tid):
                if a["name"] == aname:
                    p = Path(a["path"])
                    if p.is_file():
                        return p.read_text(encoding="utf-8", errors="replace")[:12000]
        cand = Path(loop.artefacts_path) / f"task-{tid}" / Path(aname).name
        if cand.is_file():
            return cand.read_text(encoding="utf-8", errors="replace")[:12000]
        return json.dumps({"error": f"Artefact '{aname}' not found for task #{tid}"})

    def _tool_search_context(self, args: dict[str, Any]) -> str:
        loop = self._loop
        query = str(args.get("query") or "").strip()
        k = int(args.get("k") or 5)
        hits: list[dict[str, Any]] = []
        if loop.vectors is not None and getattr(loop.vectors, "enabled", False):
            try:
                hits.extend(loop.vectors.search(query, k=k))
            except Exception as exc:  # noqa: BLE001
                log.debug("paper search_context vector query failed: %s", exc)
        q_terms = [w.lower() for w in re.findall(r"\w+", query) if len(w) > 2]
        scored: list[tuple[int, dict[str, Any]]] = []
        for t in loop._verified_tasks_list():
            hay = f"{t['title']} {t['result']}".lower()
            score = sum(hay.count(term) for term in q_terms) if q_terms else 1
            if score > 0:
                scored.append((score, {"id": t["id"], "title": t["title"], "snippet": t["result"][:800]}))
        scored.sort(key=lambda x: x[0], reverse=True)
        for _, item in scored[:k]:
            if not any(h.get("id") == item["id"] for h in hits):
                hits.append(item)
        loop._emit("search_context", f"Query '{query[:50]}' -> {len(hits[:k])} hit(s)")
        return json.dumps({"query": query, "results": hits[:k]})

    def _tool_query_graph(self, args: dict[str, Any]) -> str:
        loop = self._loop
        query = str(args.get("query") or "").strip()
        kind = str(args.get("kind") or "").strip()
        limit = int(args.get("limit") or 20)
        if loop.store is None or not hasattr(loop.store, "query_kg"):
            return json.dumps({"count": 0, "nodes": []})
        res = loop.store.query_kg(query=query, kind=kind, limit=limit)
        loop._emit("query_graph", f"KG query '{query[:40]}' (kind={kind or 'all'}) -> {res.get('count', 0)} node(s)")
        return json.dumps(res, default=str)[:8000]

    def _tool_read_report_section(self, args: dict[str, Any]) -> str:
        loop = self._loop
        query = str(args.get("query") or "").strip().lower()
        matches = [
            {"id": sec["id"], "title": sec["title"], "content": sec["content"][:3000]}
            for sec in loop.report_sections
            if not query or query in sec["title"].lower() or query in sec["content"].lower()
        ]
        loop._emit("read_report_section", f"Section query '{query[:40]}' -> {len(matches[:5])} match(es)")
        return json.dumps({"query": query, "matches": matches[:5]})

    def _tool_arxiv_search(self, args: dict[str, Any]) -> str:
        loop = self._loop
        q = str(args.get("query") or "")
        loop._emit("arxiv_search", f"Querying arXiv for '{q[:50]}'")
        pkg = sys.modules.get("erebor.paper")
        search_fn = getattr(pkg, "run_arxiv_search", _default_arxiv_search) if pkg is not None else _default_arxiv_search
        out = search_fn(loop._tool_ctx, args)
        loop.external_search_corpus.append(out)
        return out

    def _tool_web_search(self, args: dict[str, Any]) -> str:
        loop = self._loop
        q = str(args.get("query") or "")
        loop._emit("web_search", f"Querying web for '{q[:50]}'")
        pkg = sys.modules.get("erebor.paper")
        search_fn = getattr(pkg, "run_web_search", _default_web_search) if pkg is not None else _default_web_search
        out = search_fn(loop._tool_ctx, args)
        loop.external_search_corpus.append(out)
        return out

    def _tool_audit_manuscript(self, _args: dict[str, Any]) -> str:
        loop = self._loop
        audit = loop._audit_manuscript()
        loop._emit(
            "audit_manuscript",
            f"Audit status={audit['status']} (sections={audit['sections_drafted']}/{audit['outline_total']}, issues={len(audit['issues'])})",
        )
        return json.dumps(audit)

    def _tool_finalize_paper(self, _args: dict[str, Any]) -> str:
        loop = self._loop
        audit = loop._audit_manuscript()
        if audit["status"] != "PASS" and loop.manuscript.critique_rounds < 2:
            loop.manuscript.critique_rounds += 1
            loop._emit("finalize_paper", f"Rejected finalization (needs revision): {audit['issues']}")
            return json.dumps(
                {
                    "ok": False,
                    "status": "NEEDS_REVISION",
                    "message": "Manuscript failed audit checks. Please fix the issues below before finalizing.",
                    "audit": audit,
                }
            )
        loop.manuscript.finalized = True
        loop._emit("finalize_paper", f"Finalized manuscript ({audit['total_chars']} chars)", push_manuscript=True)
        return json.dumps({"ok": True, "status": "FINALIZED", "audit": audit})

    _TOOL_HANDLERS: dict[str, Callable[["PaperToolDispatcher", dict[str, Any]], str]] = {
        "set_outline": _tool_set_outline,
        "write_section": _tool_write_section,
        "set_references": _tool_set_references,
        "read_manuscript": _tool_read_manuscript,
        "list_verified_tasks": _tool_list_verified_tasks,
        "read_task_result": _tool_read_task_result,
        "read_artefact": _tool_read_artefact,
        "search_context": _tool_search_context,
        "query_graph": _tool_query_graph,
        "read_report_section": _tool_read_report_section,
        "arxiv_search": _tool_arxiv_search,
        "web_search": _tool_web_search,
        "audit_manuscript": _tool_audit_manuscript,
        "finalize_paper": _tool_finalize_paper,
    }

    def dispatch(self, name: str, args: dict[str, Any]) -> str:
        """Execute a paper-agent tool call and return JSON/text output."""
        handler = self._TOOL_HANDLERS.get(name)
        if handler is None:
            return json.dumps({"error": f"Unknown tool '{name}'"})
        try:
            return handler(self, args)
        except Exception as exc:  # noqa: BLE001
            return json.dumps({"error": f"{type(exc).__name__}: {exc}"})
