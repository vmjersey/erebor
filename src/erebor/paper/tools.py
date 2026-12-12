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
            "description": (
                "Plan or update the research paper's title and ordered section headings. "
                "Leave `abstract` omitted/empty at Stage 1 and write the final Abstract via `set_abstract` "
                "after all body sections and references are drafted."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string", "description": "Scholarly title of the research paper."},
                    "abstract": {
                        "type": "string",
                        "description": "Optional; prefer leaving empty at Stage 1 and calling `set_abstract` after body and references are written.",
                    },
                    "sections": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Ordered list of section headings for the paper (starting with Introduction, followed by body sections, ending with Conclusion).",
                    },
                    "section_plans": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "heading": {"type": "string"},
                                "subsections": {"type": "array", "items": {"type": "string"}},
                                "key_claims": {"type": "array", "items": {"type": "string"}},
                                "tables_and_figures": {"type": "array", "items": {"type": "string"}},
                                "source_tasks": {"type": "array", "items": {"type": "integer"}},
                            },
                        },
                        "description": "Optional detailed hierarchical plan per section (subsections, key theorems/claims, planned tables/equations, mapped source task IDs).",
                    },
                },
                "required": ["title", "sections"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "set_abstract",
            "description": (
                "Write or update the paper's 150-250 word Abstract. Call this AFTER all body sections "
                "and references have been written so every claim and number matches the completed manuscript."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "abstract": {"type": "string", "description": "Final 150-250 word executive abstract."},
                },
                "required": ["abstract"],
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
                        "description": (
                            "Full Markdown body for this section, preserving equations (`$$...$$` for display math, "
                            "`$...$` for inline), tables, and code blocks. Use `###` / `####` for subsections "
                            "(NEVER `##`, which is reserved for top-level section headings)."
                        ),
                    },
                },
                "required": ["heading", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_section",
            "description": (
                "Surgically replace an exact substring inside an already-drafted section without rewriting the "
                "entire section. Prefer this during Reviewer #2 revisions for targeted table/equation/prose fixes."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "heading": {"type": "string", "description": "Heading of the existing section to edit."},
                    "old_text": {"type": "string", "description": "Exact existing substring to replace."},
                    "new_text": {"type": "string", "description": "Replacement Markdown text."},
                },
                "required": ["heading", "old_text", "new_text"],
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
            "name": "read_task_results",
            "description": "Read the full verified results for multiple tasks in a single call (batch version of read_task_result).",
            "parameters": {
                "type": "object",
                "properties": {
                    "task_ids": {
                        "type": "array",
                        "items": {"type": "integer"},
                        "description": "List of task IDs to read in one batch.",
                    }
                },
                "required": ["task_ids"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_batch_digest",
            "description": (
                "Inspect the full, uncompressed Stage 0 digest for a specific task batch (e.g. batch_id=5), "
                "or omit batch_id to list all Stage 0 batches with their task IDs and titles."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "batch_id": {
                        "type": "integer",
                        "description": "1-based Stage 0 batch number to read in full (omit or 0 to list all batches).",
                    }
                },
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
                "algorithms, experiments, citations, and their typed directed relations "
                "(e.g., CONTRADICTS, PROVES, ASSUMES, BENCHMARKS, IMPLEMENTS, DEFINES, USES_SYMBOL, CITES)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Optional keyword/symbol filter."},
                    "kind": {"type": "string", "description": "Optional entity kind: Symbol, Theorem, Algorithm, Assumption, Experiment, Citation."},
                    "src_kind": {"type": "string", "description": "Optional source entity kind for directed triple filtering."},
                    "relation": {"type": "string", "description": "Optional edge relation: CONTRADICTS, PROVES, ASSUMES, BENCHMARKS, IMPLEMENTS, DEFINES, USES_SYMBOL, CITES."},
                    "dst_kind": {"type": "string", "description": "Optional target entity kind for directed triple filtering."},
                    "hops": {"type": "integer", "description": "Neighborhood depth: 1 (default) or 2 (attaches cross-task 2-hop bridges)."},
                    "limit": {"type": "integer", "description": "Max entities/triples to return (default 20)."},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "find_graph_paths",
            "description": (
                "Find multi-hop connecting chains in the Research Knowledge Graph between two concepts, "
                "symbols, theorems, or algorithms (e.g., to discover shared formulas, assumption chains, "
                "or how a refutation connects across separate tasks)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "source": {"type": "string", "description": "Starting concept, symbol, theorem, or algorithm name/keyword."},
                    "target": {"type": "string", "description": "Target concept, symbol, theorem, or algorithm name/keyword."},
                    "max_hops": {"type": "integer", "description": "Maximum path length in hops (1-5, default 4)."},
                    "limit": {"type": "integer", "description": "Maximum number of connecting paths to return (default 8)."},
                },
                "required": ["source", "target"],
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

    MAX_EXTERNAL_SEARCHES = 8

    def __init__(self, loop: PaperAgentLoop) -> None:
        self._loop = loop
        self._seen_searches: set[tuple[str, str]] = set()
        self._seen_task_reads: set[int] = set()
        self._external_search_count: int = 0
        self._kg_query_count: int = 0

    @staticmethod
    def _norm_query(q: str) -> str:
        return " ".join((q or "").strip().lower().split())

    def _tool_set_outline(self, args: dict[str, Any]) -> str:
        loop = self._loop
        if isinstance(args.get("section_plans"), list) and args["section_plans"]:
            loop.section_plans = [p for p in args["section_plans"] if isinstance(p, dict)]
        out = loop.manuscript.set_outline(
            title=str(args.get("title") or ""),
            abstract=str(args.get("abstract") or ""),
            sections=list(args.get("sections") or []),
        )
        loop._write_outline_metadata()
        loop._emit(
            "set_outline",
            f"Title: '{loop.manuscript.title}' ({len(loop.manuscript.outline)} sections)",
            push_manuscript=True,
        )
        return out

    def _tool_set_abstract(self, args: dict[str, Any]) -> str:
        loop = self._loop
        out = loop.manuscript.set_abstract(str(args.get("abstract") or ""))
        loop._write_outline_metadata()
        loop._emit(
            "set_abstract",
            f"Drafted abstract ({len(loop.manuscript.abstract)} chars)",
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

    def _tool_edit_section(self, args: dict[str, Any]) -> str:
        loop = self._loop
        heading = str(args.get("heading") or "")
        old_text = str(args.get("old_text") or "")
        new_text = str(args.get("new_text") or "")
        out = loop.manuscript.edit_section(heading=heading, old_text=old_text, new_text=new_text)
        res = json.loads(out)
        if res.get("ok"):
            loop._emit(
                "edit_section",
                f"Edited section '{res.get('heading', heading)}' ({res.get('section_chars', 0)} chars)",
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
        if tid in self._seen_task_reads:
            return json.dumps(
                {
                    "id": tid,
                    "note": f"ALREADY READ task #{tid} earlier in this session. Reuse the content already in context.",
                }
            )
        if loop.store is not None:
            detail = loop.store.task_detail(tid)
            if detail and detail.get("task"):
                self._seen_task_reads.add(tid)
                t_dict = detail["task"]
                arts = [a["name"] for a in (detail.get("artefacts") or [])]
                loop._emit("read_task_result", f"Read task #{tid} '{t_dict.get('title')}'")
                return json.dumps(
                    {
                        "id": tid,
                        "title": t_dict.get("title"),
                        "result": _clean_scaffolding(t_dict.get("result") or "")[:8000],
                        "artefacts": arts,
                    }
                )
        for t in loop._verified_tasks_list():
            if t["id"] == tid:
                self._seen_task_reads.add(tid)
                loop._emit("read_task_result", f"Read section #{tid} '{t['title']}'")
                return json.dumps({"id": tid, "title": t["title"], "result": str(t["result"])[:8000], "artefacts": []})
        return json.dumps({"error": f"No task or section found with id={tid}"})

    def _tool_read_task_results(self, args: dict[str, Any]) -> str:
        raw_ids = args.get("task_ids") or []
        results: list[dict[str, Any]] = []
        for raw in raw_ids:
            try:
                tid = int(raw)
            except (TypeError, ValueError):
                continue
            item = json.loads(self._tool_read_task_result({"task_id": tid}))
            results.append(item)
        return json.dumps({"count": len(results), "tasks": results})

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
        src_kind = str(args.get("src_kind") or "").strip()
        relation = str(args.get("relation") or "").strip()
        dst_kind = str(args.get("dst_kind") or "").strip()
        default_hops = getattr(loop, "kg_hops", 2)
        raw_hops = args.get("hops")
        hops = max(1, min(2, int(raw_hops if raw_hops is not None else min(2, default_hops))))
        limit = int(args.get("limit") or 20)
        if loop.store is None or not hasattr(loop.store, "query_kg"):
            return json.dumps({"count": 0, "nodes": []})
        self._kg_query_count += 1
        try:
            res = loop.store.query_kg(
                query=query,
                kind=kind,
                limit=limit,
                src_kind=src_kind,
                relation=relation,
                dst_kind=dst_kind,
                hops=hops,
            )
        except TypeError:
            res = loop.store.query_kg(query=query, kind=kind, limit=limit)
        flt = ", ".join(
            p
            for p in (
                f"kind={kind}" if kind else "",
                f"src={src_kind}" if src_kind else "",
                f"rel={relation}" if relation else "",
                f"dst={dst_kind}" if dst_kind else "",
                f"hops={hops}" if hops > 1 else "",
            )
            if p
        ) or "all"
        loop._emit("query_graph", f"KG query '{query[:40]}' ({flt}) -> {res.get('count', 0)} node(s)")
        return json.dumps(res, default=str)[:8000]

    def _tool_find_graph_paths(self, args: dict[str, Any]) -> str:
        loop = self._loop
        source = str(args.get("source") or "").strip()
        target = str(args.get("target") or "").strip()
        default_max_hops = max(2, min(5, int(getattr(loop, "kg_hops", 2) or 2) + 2))
        max_hops = max(1, min(5, int(args.get("max_hops") or default_max_hops)))
        limit = max(1, min(20, int(args.get("limit") or 8)))
        if loop.store is None or not hasattr(loop.store, "find_kg_paths"):
            return json.dumps({"source": source, "target": target, "count": 0, "paths": []})
        self._kg_query_count += 1
        res = loop.store.find_kg_paths(source, target, max_hops=max_hops, limit=limit)
        loop._emit(
            "find_graph_paths",
            f"KG paths '{source[:30]}' -> '{target[:30]}' (max_hops={max_hops}) -> {res.get('count', 0)} path(s)",
        )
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
        norm = self._norm_query(q)
        if ("arxiv_search", norm) in self._seen_searches:
            return (
                f"ALREADY SEARCHED (arxiv_search) for {q!r}. "
                "Reuse the earlier results already in context and proceed to drafting with `set_outline` / `write_section`."
            )
        if self._external_search_count >= self.MAX_EXTERNAL_SEARCHES:
            return (
                f"EXTERNAL SEARCH BUDGET REACHED ({self.MAX_EXTERNAL_SEARCHES} calls used). "
                "Stop searching and use the verified tasks, KG Citation nodes, and prior search results to draft sections now."
            )
        self._seen_searches.add(("arxiv_search", norm))
        self._external_search_count += 1
        loop._emit("arxiv_search", f"Querying arXiv for '{q[:50]}' ({self._external_search_count}/{self.MAX_EXTERNAL_SEARCHES})")
        pkg = sys.modules.get("erebor.paper")
        search_fn = getattr(pkg, "run_arxiv_search", _default_arxiv_search) if pkg is not None else _default_arxiv_search
        out = search_fn(loop._tool_ctx, args)
        loop.external_search_corpus.append(out)
        return out

    def _tool_web_search(self, args: dict[str, Any]) -> str:
        loop = self._loop
        q = str(args.get("query") or "")
        norm = self._norm_query(q)
        if ("web_search", norm) in self._seen_searches:
            return (
                f"ALREADY SEARCHED (web_search) for {q!r}. "
                "Reuse the earlier results already in context and proceed to drafting with `set_outline` / `write_section`."
            )
        if self._external_search_count >= self.MAX_EXTERNAL_SEARCHES:
            return (
                f"EXTERNAL SEARCH BUDGET REACHED ({self.MAX_EXTERNAL_SEARCHES} calls used). "
                "Stop searching and use the verified tasks, KG Citation nodes, and prior search results to draft sections now."
            )
        self._seen_searches.add(("web_search", norm))
        self._external_search_count += 1
        loop._emit("web_search", f"Querying web for '{q[:50]}' ({self._external_search_count}/{self.MAX_EXTERNAL_SEARCHES})")
        pkg = sys.modules.get("erebor.paper")
        search_fn = getattr(pkg, "run_web_search", _default_web_search) if pkg is not None else _default_web_search
        out = search_fn(loop._tool_ctx, args)
        loop.external_search_corpus.append(out)
        return out

    def _tool_read_batch_digest(self, args: dict[str, Any]) -> str:
        loop = self._loop
        batches = list(getattr(loop, "stage0_batches", None) or [])
        if not batches:
            return json.dumps({"batches": [], "note": "No Stage 0 batch digests were recorded for this run."})
        bid = int(args.get("batch_id") or 0)
        if bid <= 0:
            return json.dumps(
                {
                    "batch_count": len(batches),
                    "batches": [
                        {
                            "batch": b["batch"],
                            "task_count": b["task_count"],
                            "task_ids": b["task_ids"],
                            "titles": b["titles"][:8],
                            "digest_chars": b["digest_chars"],
                        }
                        for b in batches
                    ],
                }
            )
        for b in batches:
            if int(b.get("batch") or 0) == bid:
                return json.dumps(
                    {
                        "batch": b["batch"],
                        "task_count": b["task_count"],
                        "task_ids": b["task_ids"],
                        "titles": b["titles"],
                        "digest": b["digest"],
                    }
                )
        return json.dumps({"error": f"Batch {bid} not found (valid: 1..{len(batches)})"})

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
        "set_abstract": _tool_set_abstract,
        "write_section": _tool_write_section,
        "edit_section": _tool_edit_section,
        "set_references": _tool_set_references,
        "read_manuscript": _tool_read_manuscript,
        "list_verified_tasks": _tool_list_verified_tasks,
        "read_task_result": _tool_read_task_result,
        "read_task_results": _tool_read_task_results,
        "read_batch_digest": _tool_read_batch_digest,
        "read_artefact": _tool_read_artefact,
        "search_context": _tool_search_context,
        "query_graph": _tool_query_graph,
        "find_graph_paths": _tool_find_graph_paths,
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
