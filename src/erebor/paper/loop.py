"""Multi-turn agentic paper-authoring loop and public generation entrypoints."""
from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

from ..logging import console, get_logger
from ..prompts.paper import (
    PAPER_AUDIT_REVIEW_TEMPLATE,
    PAPER_EXPAND_OUTLINE_USER_TEMPLATE,
    PAPER_INITIAL_USER_TEMPLATE,
    PAPER_OUTLINE_USER_TEMPLATE,
    PAPER_PENDING_NUDGE_TEMPLATE,
    PAPER_SECTION_DRAFT_TEMPLATE,
    PAPER_SELF_CRITIQUE_TEMPLATE,
    resolve_paper_prompt,
)
from ..tools import ToolContext
from .manuscript import (
    PaperManuscript,
    _clean_scaffolding,
    _detect_scaffolding_leaks,
    _extract_references,
    _norm_heading_key,
    _parse_report_sections,
)
from .tools import PAPER_TOOLS, PaperToolDispatcher

if TYPE_CHECKING:
    from ..llm import LLMClient
    from ..store.db import TaskStore
    from ..store.vectors import VectorStore

log = get_logger()

ProgressCallback = Callable[[str, str, str | None], None]


class PaperAgentLoop:
    """Multi-turn agentic loop for authoring and auditing a research paper."""

    def __init__(
        self,
        report_text: str,
        question: str = "",
        llm: LLMClient | None = None,
        store: TaskStore | None = None,
        vectors: VectorStore | None = None,
        artefacts_path: str = "artefacts",
        max_turns: int = 30,
        kg_hops: int = 2,
        thread_num: int = 4,
        temperature: float | None = None,
        outline_passes: int = 2,
        max_output_tokens: int = 16384,
        on_progress: ProgressCallback | None = None,
        require_llm: bool = False,
    ) -> None:
        self.report_text = report_text
        self.question = question
        self.llm = llm
        self.store = store
        self.vectors = vectors
        self.artefacts_path = artefacts_path
        self.max_turns = max_turns
        self.kg_hops = max(1, min(5, int(kg_hops or 2)))
        self.thread_num = max(1, min(32, int(thread_num or 4)))
        self.temperature = float(temperature) if temperature is not None else None
        self.outline_passes = max(1, min(5, int(outline_passes or 2)))
        self.max_output_tokens = max(1024, int(max_output_tokens or 16384))
        self.metadata_dir = Path(artefacts_path) / "paper_metadata"
        self.paper_version: int = self._next_paper_version()
        self.version_metadata_dir = self.metadata_dir / f"v{self.paper_version}"
        self.on_progress = on_progress
        self.require_llm = require_llm
        self.manuscript = PaperManuscript()

        self.intro, self.report_sections = _parse_report_sections(report_text)
        self.source_refs = _extract_references(report_text)
        self._seed_kg_citations()
        self.external_search_corpus: list[str] = []
        self.corpus_digest: str = ""
        self.synthesis_memo: str = ""
        self.outline_blueprint: str = ""
        self.section_plans: list[dict[str, Any]] = []
        self.reviewed_task_ids: set[int] = set()
        self.stage0_batches: list[dict[str, Any]] = []
        self.turns_used: int = 0
        self._batch_count: int = 0
        self._audit_history: list[dict[str, Any]] = []
        self._reviewer_notes: list[str] = []
        self._reviewer_turn_count: int = 0
        self._retry_backoff_base: float = 2.0
        self._tool_ctx = ToolContext(workdir=artefacts_path)
        self._dispatcher = PaperToolDispatcher(self)

    def _next_paper_version(self) -> int:
        """Determine the upcoming paper version number for `paper_metadata/v<N>/`."""
        if self.store is not None and hasattr(self.store, "list_paper_versions"):
            try:
                versions = self.store.list_paper_versions() or []
                if versions:
                    return max(int(v.get("version") or 0) for v in versions) + 1
            except Exception:  # noqa: BLE001
                pass
        try:
            if self.metadata_dir.is_dir():
                existing = [
                    int(p.name[1:])
                    for p in self.metadata_dir.iterdir()
                    if p.is_dir() and p.name.startswith("v") and p.name[1:].isdigit()
                ]
                if existing:
                    return max(existing) + 1
        except OSError:
            pass
        return 1

    def _llm_temp(self, default: float) -> float:
        return self.temperature if self.temperature is not None else default

    def _call_llm_with_retry(
        self,
        fn: Callable[..., Any],
        *args: Any,
        stage: str = "",
        label: str = "LLM call",
        max_attempts: int = 3,
        **kwargs: Any,
    ) -> Any:
        """Invoke an LLM method with retry + exponential backoff on transient `LLMConnectionError`."""
        from ..agent_loop import _call_with_llm_overrides
        from ..llm import LLMConnectionError

        attempts = max(1, int(max_attempts))
        for attempt in range(1, attempts + 1):
            try:
                return _call_with_llm_overrides(fn, *args, **kwargs)
            except LLMConnectionError as exc:
                if exc.is_fatal_auth_or_quota or attempt >= attempts:
                    raise
                delay = max(0.0, float(self._retry_backoff_base)) * (2 ** (attempt - 1))
                short_err = str(exc).replace("\n", " ")[:160]
                log.warning(
                    "paper-agent %s failed (attempt %d/%d, %s); retrying in %.1fs",
                    label,
                    attempt,
                    attempts,
                    short_err,
                    delay,
                )
                if stage:
                    self._emit(
                        stage,
                        f"Transient LLM error during {label} (attempt {attempt}/{attempts}: {short_err}); retrying...",
                    )
                if delay > 0:
                    time.sleep(delay)
        raise RuntimeError(f"Unreachable retry exit for {label}")

    def _write_metadata_file(self, filename: str, content: str) -> Path | None:
        """Persist a paper-creation inspection artifact into both `paper_metadata/v<N>/` and `paper_metadata/`."""
        dest: Path | None = None
        for target_dir in (self.version_metadata_dir, self.metadata_dir):
            try:
                target_dir.mkdir(parents=True, exist_ok=True)
                p = target_dir / filename
                p.write_text(content, encoding="utf-8")
                if dest is None:
                    dest = p
            except OSError as exc:
                log.debug("paper-agent failed to write metadata %s in %s: %s", filename, target_dir, exc)
        return dest

    def _append_metadata_line(self, filename: str, line: str) -> None:
        """Append one JSONL/text line to both `paper_metadata/v<N>/<filename>` and `paper_metadata/<filename>`."""
        for target_dir in (self.version_metadata_dir, self.metadata_dir):
            try:
                target_dir.mkdir(parents=True, exist_ok=True)
                with (target_dir / filename).open("a", encoding="utf-8") as fh:
                    fh.write(line + "\n")
            except OSError as exc:
                log.debug("paper-agent failed to append metadata %s in %s: %s", filename, target_dir, exc)

    def _reset_metadata_file(self, filename: str) -> None:
        """Truncate/initialize a streaming metadata file at the start of a new paper run."""
        self._write_metadata_file(filename, "")

    @staticmethod
    def _summarize_tool_call(name: str, args: dict[str, Any]) -> dict[str, Any]:
        """Compact summary of a tool call for `turn_trace.jsonl` (avoids dumping full prose)."""
        summary: dict[str, Any] = {"name": name}
        if not isinstance(args, dict):
            return summary
        for key in ("heading", "title", "query", "relation", "kind", "source", "target", "task_id"):
            val = args.get(key)
            if val is not None and str(val).strip():
                summary[key] = str(val).strip()[:120]
        if "content" in args and isinstance(args["content"], str):
            summary["content_chars"] = len(args["content"])
        if "sections" in args and isinstance(args["sections"], list):
            summary["sections_count"] = len(args["sections"])
        if "references" in args and isinstance(args["references"], list):
            summary["references_count"] = len(args["references"])
        return summary

    def _write_references_audit(self) -> None:
        flagged: list[str] = []
        for entry in self._audit_history:
            for issue in entry.get("issues") or []:
                if "Unverified references" in str(issue) or "citation" in str(issue).lower():
                    if str(issue) not in flagged:
                        flagged.append(str(issue))
        payload = {
            "seeded_source_refs_count": len(self.source_refs),
            "seeded_source_refs": list(self.source_refs),
            "external_search_hits_count": len(self.external_search_corpus),
            "external_search_hits": [s[:400] for s in self.external_search_corpus],
            "final_references_count": len(self.manuscript.references),
            "final_references": list(self.manuscript.references),
            "unverified_flagged_in_audits": flagged,
        }
        self._write_metadata_file("references_audit.json", json.dumps(payload, indent=2) + "\n")

    def _write_run_summary(
        self,
        *,
        started_at: str,
        duration_s: float,
        verified_tasks: int,
        finished_reason: str,
        final_chars: int,
    ) -> None:
        from datetime import datetime, timezone

        latest_audit = self._audit_history[-1] if self._audit_history else None
        payload = {
            "version": self.paper_version,
            "question": self.question,
            "started_at": started_at,
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "duration_s": round(duration_s, 2),
            "turns_used": self.turns_used,
            "max_turns": self.max_turns,
            "finished_reason": finished_reason,
            "kg_hops": self.kg_hops,
            "thread_num": self.thread_num,
            "temperature": self.temperature,
            "outline_passes": self.outline_passes,
            "max_output_tokens": self.max_output_tokens,
            "outline_blueprint_chars": len(self.outline_blueprint),
            "verified_tasks": verified_tasks,
            "reviewed_tasks": len(self.reviewed_task_ids),
            "batch_count": self._batch_count,
            "kg_queries_made": int(getattr(self._dispatcher, "_kg_query_count", 0) or 0),
            "reviewer_turns": self._reviewer_turn_count,
            "audit_rounds": len(self._audit_history),
            "final_audit_status": (latest_audit or {}).get("status") if latest_audit else None,
            "final_chars": final_chars,
            "sections_count": len(self.manuscript.sections),
            "references_count": len(self.manuscript.references),
            "metadata_dir": str(self.version_metadata_dir),
        }
        self._write_metadata_file("run_summary.json", json.dumps(payload, indent=2) + "\n")

    def _write_outline_metadata(self) -> None:
        lines = [f"# {self.manuscript.title or '(untitled)'}", ""]
        if self.manuscript.outline:
            lines.append("## Outline")
            lines.extend(f"{i}. {sec}" for i, sec in enumerate(self.manuscript.outline, 1))
            lines.append("")
        if self.section_plans:
            lines.append("## Structured Section Plans")
            for plan in self.section_plans:
                heading = str(plan.get("heading") or "").strip()
                if heading:
                    lines.append(f"### {heading}")
                subs = [str(s).strip() for s in (plan.get("subsections") or []) if str(s).strip()]
                if subs:
                    lines.append("- **Subsections:** " + "; ".join(subs))
                claims = [str(c).strip() for c in (plan.get("key_claims") or []) if str(c).strip()]
                if claims:
                    lines.append("- **Key Claims / Theorems:** " + "; ".join(claims))
                tabs = [str(t).strip() for t in (plan.get("tables_and_figures") or []) if str(t).strip()]
                if tabs:
                    lines.append("- **Tables / Figures / Pseudocode:** " + "; ".join(tabs))
                srcs = [int(t) for t in (plan.get("source_tasks") or []) if str(t).isdigit()]
                if srcs:
                    lines.append("- **Source Tasks:** " + ", ".join(f"#{t}" for t in srcs))
                lines.append("")
        if self.outline_blueprint.strip():
            lines.extend(["## Detailed Hierarchical Blueprint (Stage 0.75)", "", self.outline_blueprint.strip(), ""])
        if self.manuscript.abstract.strip():
            lines.extend(["## Abstract", "", self.manuscript.abstract.strip(), ""])
        self._write_metadata_file("outline.md", "\n".join(lines).strip() + "\n")

    def _write_reviewer_metadata(self) -> None:
        if self._reviewer_notes:
            self._write_metadata_file("mandatory_reviewer.md", "\n\n---\n\n".join(self._reviewer_notes).strip() + "\n")

    def _seed_kg_citations(self) -> None:
        """Seed `source_refs` from verified Knowledge Graph Citation nodes so citations are known up front."""
        if self.store is None or not hasattr(self.store, "query_kg"):
            return
        try:
            res = self.store.query_kg(kind="Citation", limit=50)
        except Exception:  # noqa: BLE001
            return
        seen = {r.strip().lower() for r in self.source_refs}
        for node in (res or {}).get("nodes") or []:
            name = str(node.get("name") or "").strip()
            summary = str(node.get("summary") or "").strip()
            entry = f"{name} — {summary}" if (name and summary and name.lower() not in summary.lower()) else (summary or name)
            key = entry.strip().lower()
            if entry and key not in seen:
                seen.add(key)
                self.source_refs.append(entry)

    def _emit(self, stage: str, message: str, push_manuscript: bool = False) -> None:
        console(f"  paper-agent [{stage}] {message}")
        log.info("paper-agent [%s] %s", stage, message)
        if self.on_progress is not None:
            md = self.manuscript.render() if (push_manuscript and (self.manuscript.title or self.manuscript.sections)) else None
            try:
                self.on_progress(stage, message, md)
            except Exception:
                pass

    def _verified_tasks_list(self) -> list[dict[str, Any]]:
        """Return verified tasks from store, or synthesized virtual tasks from report sections."""
        items: list[dict[str, Any]] = []
        if self.store is not None:
            try:
                db_tasks = self.store.get_tasks(["verified"])
                for t in sorted(db_tasks, key=lambda x: x.priority, reverse=True):
                    cleaned_res = _clean_scaffolding(t.result or "")
                    items.append(
                        {
                            "id": t.id,
                            "title": t.title,
                            "priority": t.priority,
                            "result": cleaned_res,
                            "preview": cleaned_res[:240],
                        }
                    )
            except Exception:
                pass
        if not items:
            for sec in self.report_sections:
                if not sec["is_audit"]:
                    items.append(
                        {
                            "id": sec["id"],
                            "title": sec["title"],
                            "priority": 10,
                            "result": sec["content"],
                            "preview": sec["content"][:240],
                        }
                    )
        return items

    def _source_corpus_text(self) -> str:
        """Combined text of report, verified tasks, and search hits for citation verification."""
        parts = [self.report_text]
        for t in self._verified_tasks_list():
            parts.append(f"{t['title']}\n{t['result']}")
        parts.extend(self.external_search_corpus)
        return "\n".join(parts)

    def _audit_manuscript(self) -> dict[str, Any]:
        """Programmatically audit the current manuscript against source evidence."""
        issues: list[str] = []
        warnings: list[str] = []

        if not self.manuscript.title.strip():
            issues.append("Missing paper title (call `set_outline`).")
        if not self.manuscript.abstract.strip():
            issues.append("Missing abstract (call `set_abstract` after all body sections and references are written).")
        if not self.manuscript.outline:
            issues.append("No outline defined (call `set_outline`).")

        pending = [s for s in self.manuscript.outline if not self.manuscript.sections.get(s, "").strip()]
        if pending:
            issues.append(f"Undrafted outline sections remaining: {pending}. Call `write_section` for each.")

        rendered = self.manuscript.render()
        leaks = _detect_scaffolding_leaks(rendered)
        for leak in leaks:
            issues.append(f"Scaffolding leak detected: {leak}. Remove internal task/prompt artifacts.")

        corpus_lower = self._source_corpus_text().lower()
        unverified_refs: list[str] = []
        _stop = {
            "journal", "mathematics", "mathematical", "society", "american", "press",
            "university", "cambridge", "springer", "notes", "lecture", "volume", "arxiv",
            "preprint", "theory", "proceedings", "international", "conference", "annual",
            "transactions", "review", "research", "analysis", "methods", "introduction",
        }
        for ref in self.manuscript.references:
            arxiv_m = re.search(r"(\d{4}\.\d{4,5}|[a-z\-]+/\d{7})", ref, re.I)
            doi_m = re.search(r"(10\.\d{4,9}/[^\s,;\]\)]+)", ref, re.I)
            if arxiv_m or doi_m:
                id_ok = (arxiv_m and arxiv_m.group(1).lower() in corpus_lower) or (
                    doi_m and doi_m.group(1).rstrip(".").lower() in corpus_lower
                )
                if not id_ok:
                    unverified_refs.append(ref)
                continue
            words = [w for w in re.findall(r"[A-Za-z]{4,}", ref) if w.lower() not in _stop]
            years = re.findall(r"\b(?:19|20)\d{2}\b", ref)
            matched_words = {w.lower() for w in words[:6] if w.lower() in corpus_lower}
            matched_year = any(y in corpus_lower for y in years)
            if years:
                if not (matched_words and matched_year):
                    unverified_refs.append(ref)
            elif len(matched_words) < min(2, len(words)):
                unverified_refs.append(ref)

        if unverified_refs:
            issues.append(
                f"Unverified references not found in source tasks or search history: {unverified_refs}. "
                "Verify via `arxiv_search`/`web_search` or remove fabricated citations."
            )

        _placeholder_re = re.compile(
            r"(?:not available in (?:the )?(?:run )?art[ei]facts?|metadata not available|"
            r"as recorded in (?:the )?verified corpus|venue unknown|details? not available)",
            re.I,
        )
        placeholder_refs = [ref for ref in self.manuscript.references if _placeholder_re.search(ref)]
        if placeholder_refs:
            issues.append(
                f"Bibliography entries contain meta/placeholder text: {placeholder_refs}. "
                "Verify complete venue/year metadata via `arxiv_search`/`web_search` (or omit unverifiable commentary cleanly) and update via `set_references`."
            )

        if not self.manuscript.references:
            warnings.append("Bibliography is empty. Call `set_references` with verified sources.")

        if rendered and "$$" not in rendered and "\\[" not in rendered and ("$" in rendered or "\\(" in rendered):
            warnings.append(
                "Manuscript uses only inline math with no display equations (`$$...$$`). "
                "Format key theorems, definitions, recurrences, and bounds in display LaTeX blocks (`$$...$$`)."
            )
        elif rendered and "\\[" in rendered and "$$" not in rendered:
            warnings.append(
                "Manuscript uses `\\[...\\]` display math delimiters instead of Markdown `$$...$$`. "
                "Prefer `$$...$$` (and `$...$` for inline math) for consistent Markdown rendering."
            )

        if (
            rendered
            and "```" not in rendered
            and re.search(
                r"\b(?:function|algorithm|generator|generate_\w+|pseudocode|def\s+\w+)\b",
                self.question or "",
                re.I,
            )
        ):
            warnings.append(
                "Research question asks for a function/generator/algorithm, but the manuscript has no "
                "fenced code or pseudocode block (```). Add a concise, self-contained reference listing "
                "of the recommended signature, parameters, invariants, and core steps in the methodology section."
            )

        flat_h2_sections = [
            heading
            for heading, body in self.manuscript.sections.items()
            if re.search(r"(?m)^##\s+", body or "")
        ]
        if flat_h2_sections:
            warnings.append(
                f"Sections {flat_h2_sections[:4]} contain level-2 (`##`) headings inside section bodies, "
                "flattening subsections to top-level headings. Use `###` / `####` for subsections inside `write_section`."
            )

        if self.store is not None and hasattr(self.store, "kg_stats"):
            try:
                kg_edges = int((self.store.kg_stats() or {}).get("edges") or 0)
            except Exception:  # noqa: BLE001
                kg_edges = 0
            kg_queries = int(getattr(self._dispatcher, "_kg_query_count", 0) or 0)
            min_queries = 2 if kg_edges > 200 else (1 if kg_edges > 20 else 0)
            if min_queries and kg_queries < min_queries:
                warnings.append(
                    f"Knowledge Graph has {kg_edges} typed edges but only {kg_queries} `query_graph` / `find_graph_paths` call(s) "
                    f"were made (recommended >= {min_queries}). Run targeted `query_graph(hops={self.kg_hops})` and `find_graph_paths` "
                    "checks to verify cross-branch formula links and contradiction propagation before finalizing."
                )

        coverage_gaps = self._find_coverage_gaps(rendered)
        if coverage_gaps:
            gap_ids = [g["id"] for g in coverage_gaps]
            gap_list = "; ".join(f"[#{g['id']}] {g['title']}" for g in coverage_gaps)
            warnings.append(
                f"Potential coverage gaps — these verified findings were not read or matched in the draft: {gap_list}. "
                f"Inspect via `read_task_results(task_ids={gap_ids})` during self-critique and incorporate any substantive results."
            )

        blueprint_gaps = self._find_blueprint_gaps(rendered)
        if blueprint_gaps:
            warnings.append(
                f"Planned Stage 0.75 blueprint subsections missing from the drafted manuscript: {blueprint_gaps}. "
                "Add or weave these subsections into the appropriate sections using `edit_section` or `write_section`."
            )

        warnings.extend(self._check_citation_symmetry(rendered))

        self.manuscript.audited = True
        status = "PASS" if not issues else "NEEDS_REVISION"
        result = {
            "status": status,
            "issues": issues,
            "warnings": warnings,
            "sections_drafted": len(self.manuscript.sections),
            "outline_total": len(self.manuscript.outline),
            "reference_count": len(self.manuscript.references),
            "total_chars": len(rendered),
        }
        self._audit_history.append({"round": len(self._audit_history) + 1, **result})
        self._write_metadata_file(
            "audit_summary.json",
            json.dumps({"latest": result, "history": self._audit_history}, indent=2) + "\n",
        )
        return result

    def _find_coverage_gaps(self, rendered: str, max_items: int = 6) -> list[dict[str, Any]]:
        """Identify high-priority verified tasks whose distinctive title concepts do not appear in the draft."""
        if not rendered or len(self.manuscript.sections) < 2:
            return []
        tasks = self._verified_tasks_list()
        if len(tasks) < 4:
            return []
        rendered_low = rendered.lower()
        read_ids = getattr(self._dispatcher, "_seen_task_reads", set())
        _generic = {
            "task", "verify", "verified", "implement", "implementation", "test", "tests", "testing",
            "check", "audit", "report", "final", "summary", "synthesis", "analysis", "result",
            "results", "module", "script", "code", "table", "tables", "benchmark", "benchmarks",
            "from", "with", "that", "this", "into", "using", "against", "across", "over", "under",
            "independently", "correctness", "validate", "validation", "complete", "deliverable",
        }
        gaps: list[dict[str, Any]] = []
        for t in tasks[:60]:
            tid = int(t["id"])
            if tid in read_ids:
                continue
            title = str(t.get("title") or "").strip()
            toks = [
                w
                for w in re.findall(r"[a-zA-Z]{4,}", title.lower())
                if w not in _generic
            ]
            if len(toks) < 2:
                continue
            if not any(tok in rendered_low for tok in toks):
                gaps.append({"id": tid, "title": title})
                if len(gaps) >= max_items:
                    break
        return gaps

    def _find_blueprint_gaps(self, rendered: str, max_items: int = 6) -> list[str]:
        """Flag planned Stage 0.75 `###` subsections whose distinctive concepts are absent from the draft."""
        if not rendered or (not self.outline_blueprint and not self.section_plans):
            return []
        body_part = re.split(r"(?m)^##\s+References\b", rendered, maxsplit=1)[0].lower()
        planned: list[str] = []
        for m in re.finditer(r"(?m)^###\s+(?:\d+(?:\.\d+)*\.?\s*)?(.+)$", self.outline_blueprint or ""):
            sub = m.group(1).strip()
            if sub:
                planned.append(sub)
        for plan in self.section_plans or []:
            for sub in plan.get("subsections") or []:
                s = str(sub).strip()
                if s and s not in planned:
                    planned.append(s)
        if not planned:
            return []
        _generic = {
            "introduction", "conclusion", "summary", "overview", "background", "motivation",
            "results", "discussion", "analysis", "methods", "methodology", "approach", "problem",
            "statement", "framework", "setup", "notation", "definitions", "contributions", "roadmap",
            "organization", "limitations", "future", "work", "open", "questions", "closing", "remark",
            "section", "subsection", "table", "tables", "proof", "proofs", "bounds", "theory",
            "empirical", "evaluation", "benchmarks", "benchmark", "experiments", "experimental",
        }
        missing: list[str] = []
        for sub in planned:
            toks = [w for w in re.findall(r"[a-zA-Z]{4,}", sub.lower()) if w not in _generic]
            if len(toks) < 2:
                continue
            if not any(tok in body_part for tok in toks):
                missing.append(sub)
                if len(missing) >= max_items:
                    break
        return missing

    def _check_citation_symmetry(self, rendered: str) -> list[str]:
        """Check 1-to-1 symmetry between inline body citations and `## References` entries."""
        if not rendered or not self.manuscript.references:
            return []
        body_part = re.split(r"(?m)^##\s+References\b", rendered, maxsplit=1)[0]
        body_low = body_part.lower()
        warns: list[str] = []

        # 1. Check whether each bibliography entry is actually cited in the body
        uncited: list[str] = []
        ref_pairs: set[tuple[str, str]] = set()
        ref_years_by_surname: dict[str, set[str]] = {}
        for idx, ref in enumerate(self.manuscript.references, 1):
            r_clean = str(ref or "").strip()
            if not r_clean:
                continue
            m_yr = re.search(r"\b(19\d{2}|20\d{2})\b", r_clean)
            yr = m_yr.group(1) if m_yr else ""
            # First word / surname before comma or space
            m_sur = re.match(r"^(?:\[\d+\]\s*)?([A-Za-zÀ-ÖØ-öø-ÿ][A-Za-zÀ-ÖØ-öø-ÿ\-']{2,})", r_clean)
            sur = m_sur.group(1).lower() if m_sur else ""
            if sur and yr:
                ref_pairs.add((sur, yr))
                ref_years_by_surname.setdefault(sur, set()).add(yr)
            cited_numeric = bool(re.search(rf"\[{idx}\]", body_part))
            cited_author = bool(sur and sur in body_low and (not yr or yr in body_low))
            if not cited_numeric and not cited_author:
                uncited.append(f"[{idx}] {r_clean[:70]}")
        if uncited:
            warns.append(
                f"Uncited bibliography entries ({len(uncited)}): {uncited[:5]}. "
                "Cite them in the relevant body sections or remove unused references."
            )

        # 2. Check explicit `Author (Year)` or `(Author, Year)` inline cites against References
        missing_refs: list[str] = []
        seen_missing: set[tuple[str, str]] = set()
        for pat in (
            r"\b([A-Z][a-z]{2,})(?:\s+et\s+al\.|\s+(?:&|and|–|-)\s+[A-Z][a-z]{2,})?\s*\((19\d{2}|20\d{2})\)",
            r"\(([A-Z][a-z]{2,})(?:\s+et\s+al\.|\s+(?:&|and|–|-)\s+[A-Z][a-z]{2,})?,\s*(19\d{2}|20\d{2})\)",
        ):
            for m in re.finditer(pat, body_part):
                sur = m.group(1).lower()
                yr = m.group(2)
                if sur in {"section", "table", "figure", "theorem", "lemma", "corollary", "algorithm", "definition"}:
                    continue
                if (sur, yr) not in ref_pairs and yr not in ref_years_by_surname.get(sur, set()):
                    if (sur, yr) not in seen_missing:
                        seen_missing.add((sur, yr))
                        missing_refs.append(f"{m.group(1)} ({yr})")
        if missing_refs:
            warns.append(
                f"Inline body citations not matched in References: {missing_refs[:5]}. "
                "Add verified bibliography entries via `set_references` or correct the year/spelling."
            )
        return warns

    def _dispatch_tool(self, name: str, args: dict[str, Any]) -> str:
        """Execute a paper-agent tool call and return JSON/text output."""
        return self._dispatcher.dispatch(name, args)

    def _run_staged_llm_loop(self) -> str:
        """Agentic loop driver for models that do not emit native OpenAI tool_calls:
        programmatically orchestrates Stage 1 (Outline) -> Stage 2 (Context Search + Section-by-Section
        LLM Drafting) -> Stage 3 (Audit & Citation Check) -> Stage 4 (Self-Critique & Revision)."""
        assert self.llm is not None
        tasks = self._verified_tasks_list()
        toc = "\n".join(f"- [#{t['id']}] {t['title']}: {t['preview'][:140]}" for t in tasks[:25])

        # Stage 1: Outline & Abstract
        self._emit("outline", "Stage 1/4: Planning paper outline and abstract from verified findings...")
        outline_prompt = PAPER_OUTLINE_USER_TEMPLATE.format(
            question=self.question or "See report summary",
            summary=self.intro or self.report_text[:2000],
            count=len(tasks),
            toc=toc,
        )
        raw_outline = self.llm.chat(
            [
                {"role": "system", "content": resolve_paper_prompt("outline")},
                {"role": "user", "content": outline_prompt},
            ]
        )
        title = "Research Synthesis"
        if self.question:
            q_clean = self.question.strip().rstrip("?.")
            if len(q_clean) > 5:
                title = f"Investigation into {q_clean}: A Formal Research Synthesis"
        abstract = self.intro or "This paper synthesizes the verified findings of the research run."
        planned_sections: list[dict[str, str]] = []

        try:
            m = re.search(r"\{[\s\S]*\}", raw_outline)
            if m:
                parsed = json.loads(m.group(0))
                if parsed.get("title"):
                    title = str(parsed["title"])
                if parsed.get("abstract"):
                    abstract = str(parsed["abstract"])
                for s in parsed.get("sections") or []:
                    if isinstance(s, dict) and s.get("heading"):
                        planned_sections.append(
                            {"heading": str(s["heading"]).lstrip("#").strip(), "query": str(s.get("query") or s["heading"])}
                        )
                    elif isinstance(s, str) and s.strip():
                        planned_sections.append({"heading": s.lstrip("#").strip(), "query": s.strip()})
        except Exception:
            pass

        if not planned_sections:
            planned_sections = [
                {"heading": "Introduction and Problem Formulation", "query": self.question or "introduction problem formulation"},
                {"heading": "Prior Art and Baseline Bottlenecks", "query": "baseline prior work limitations"},
                {"heading": "Proposed Methods and Theoretical Constructions", "query": "proposed algorithm method construction theorem"},
                {"heading": "Experimental Evaluation and Analysis", "query": "benchmark experiment table evaluation"},
                {"heading": "Conclusion", "query": "conclusion summary limitations"},
            ]

        self._dispatch_tool(
            "set_outline",
            {
                "title": title,
                "abstract": abstract,
                "sections": [s["heading"] for s in planned_sections],
            },
        )

        # Stage 2: Draft section-by-section using search_context and read_report_section
        for idx, sec_spec in enumerate(planned_sections, 1):
            heading = sec_spec["heading"]
            query = sec_spec["query"]
            self._emit("drafting", f"Stage 2/4: Retrieving context and drafting section {idx}/{len(planned_sections)} '{heading}'...")
            ctx_json = self._dispatch_tool("search_context", {"query": query, "k": 5})
            sec_json = self._dispatch_tool("read_report_section", {"query": heading.split()[0] if heading.split() else query})

            sec_prompt = PAPER_SECTION_DRAFT_TEMPLATE.format(
                title=self.manuscript.title,
                meta=f"Progress: section {idx}/{len(planned_sections)}\n",
                heading=heading,
                ctx_json=ctx_json[:6000],
                sec_json=(self.corpus_digest[:12000] if self.corpus_digest else sec_json[:4000]),
            )
            sec_body = self.llm.chat(
                [
                    {"role": "system", "content": resolve_paper_prompt("system")},
                    {"role": "user", "content": sec_prompt},
                ]
            )
            sec_body = re.sub(rf"^#+\s*{re.escape(heading)}\s*\n+", "", (sec_body or "").strip(), flags=re.I)
            if sec_body.strip():
                self._dispatch_tool("write_section", {"heading": heading, "content": sec_body})

        # Stage 3: Set references & run audit
        self._emit("audit", "Stage 3/4: Compiling bibliography and auditing manuscript...")
        if self.source_refs:
            self._dispatch_tool("set_references", {"references": self.source_refs})
        audit = json.loads(self._dispatch_tool("audit_manuscript", {}))

        # Stage 4: Self-Critique & Revision
        self._emit("critique", f"Stage 4/4: Running self-critique verification (audit={audit['status']})...")
        if audit.get("issues"):
            corpus_lower = self._source_corpus_text().lower()
            valid_refs = [
                r for r in self.manuscript.references
                if any(w.lower() in corpus_lower for w in re.findall(r"[A-Za-z]{4,}", r)[:3])
            ]
            if valid_refs:
                self._dispatch_tool("set_references", {"references": valid_refs})

        self._dispatch_tool("finalize_paper", {"summary_note": "Completed 4-stage agentic loop."})
        return self.manuscript.render()

    def _complete_pending_sections(self) -> None:
        """Draft any remaining undrafted sections in the outline (and ensure a Conclusion section exists)
        using direct per-section LLM calls (or deterministic task context if LLM is unavailable)."""
        intro_body = "\n".join(self.manuscript.sections.values())
        mentions_later_sections = bool(re.search(r"(?:§\s*[3-9]|Section\s+[3-9])", intro_body))
        if len(self.manuscript.outline) < 4 and (mentions_later_sections or not self.manuscript.has_conclusion()):
            added_from_llm = False
            if self.llm is not None and hasattr(self.llm, "chat"):
                try:
                    expand_prompt = PAPER_EXPAND_OUTLINE_USER_TEMPLATE.format(
                        title=self.manuscript.title or self.question,
                        outline=list(self.manuscript.outline),
                        intro_body=intro_body[:3500],
                    )
                    raw_arr = self.llm.chat(
                        [
                            {"role": "system", "content": resolve_paper_prompt("expand_outline")},
                            {"role": "user", "content": expand_prompt},
                        ]
                    ) or ""
                    m = re.search(r"\[[\s\S]*\]", raw_arr)
                    if m:
                        arr = json.loads(m.group(0))
                        if isinstance(arr, list):
                            for item in arr:
                                if isinstance(item, str) and item.strip():
                                    clean_item = item.strip().lstrip("#").strip()
                                    if not any(_norm_heading_key(clean_item) == _norm_heading_key(ex) for ex in self.manuscript.outline):
                                        self.manuscript.outline.append(clean_item)
                                        added_from_llm = True
                except Exception:
                    pass
            if not added_from_llm and len(self.manuscript.outline) < 3:
                for default_sec in [
                    "Prior Art and Baseline Analysis",
                    "Proposed Methods and Findings",
                    "Experimental Evaluation",
                    "Conclusion",
                ]:
                    if not any(_norm_heading_key(default_sec) == _norm_heading_key(ex) for ex in self.manuscript.outline):
                        self.manuscript.outline.append(default_sec)

        if not self.manuscript.has_conclusion() and not any("conclusion" in s.lower() for s in self.manuscript.outline):
            self.manuscript.outline.append("Conclusion")

        pending = list(self.manuscript.pending_sections())
        if not pending:
            return

        self._emit("completing", f"Completing {len(pending)} remaining outline section(s): {pending}")
        for idx, heading in enumerate(pending, 1):
            self._emit("drafting", f"Drafting pending section {idx}/{len(pending)}: '{heading}'...")
            ctx_json = self._dispatch_tool("search_context", {"query": heading, "k": 5})
            sec_json = self._dispatch_tool("read_report_section", {"query": _norm_heading_key(heading).split()[0] if _norm_heading_key(heading).split() else heading})

            sec_body = ""
            if self.llm is not None and hasattr(self.llm, "chat"):
                try:
                    drafted_so_far = ", ".join(s for s in self.manuscript.outline if self.manuscript.sections.get(s, "").strip())
                    sec_prompt = PAPER_SECTION_DRAFT_TEMPLATE.format(
                        title=self.manuscript.title or self.question,
                        meta=f"Abstract: {self.manuscript.abstract[:600]}\nSections already drafted: {drafted_so_far}\n",
                        heading=heading,
                        ctx_json=ctx_json[:6000],
                        sec_json=sec_json[:4000],
                    )
                    sec_body = self.llm.chat(
                        [
                            {"role": "system", "content": resolve_paper_prompt("system")},
                            {"role": "user", "content": sec_prompt},
                        ]
                    ) or ""
                except Exception as exc:  # noqa: BLE001
                    log.warning("paper-agent _complete_pending_sections LLM call failed for '%s': %s", heading, exc)

            if not sec_body.strip():
                try:
                    hits = json.loads(ctx_json).get("results") or []
                except Exception:
                    hits = []
                if "conclusion" in heading.lower():
                    sec_body = (
                        f"{self.intro or 'The verified findings establish the final resolution of the research question.'}\n\n"
                        + "\n\n".join(f"**{h.get('title')}:** {h.get('snippet', '')}" for h in hits[:3] if h.get("snippet"))
                    ).strip()
                elif hits:
                    sec_body = "\n\n".join(f"### {h.get('title')}\n\n{h.get('snippet', '')}" for h in hits[:3] if h.get("snippet"))
                else:
                    sec_body = self.intro or "See verified findings in the preceding sections."

            if sec_body.strip():
                self._dispatch_tool("write_section", {"heading": heading, "content": sec_body})

    def _batch_char_budget(self) -> int:
        """Compute per-batch character budget dynamically from the LLM's `max_input_tokens`.

        Capped at 90,000 chars (~22.5k tokens) so Stage 0 batches stay dense enough for cross-task
        context without over-compressing into short summaries.
        """
        llm_cfg = getattr(self.llm, "config", None)
        max_in = int(getattr(llm_cfg, "max_input_tokens", 0) or 0)
        if max_in > 0:
            return max(12_000, min(90_000, int(max_in * 4 * 0.45)))
        return 64_000

    def _group_and_order_tasks(self, tasks: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
        """Group verified tasks by DAG lineage (parent -> child) and order groups by KG entity affinity."""
        if len(tasks) <= 1 or self.store is None or not hasattr(self.store, "get_task_grouping_signals"):
            return [[t] for t in tasks]
        try:
            signals = self.store.get_task_grouping_signals([int(t["id"]) for t in tasks]) or {}
        except Exception:  # noqa: BLE001
            return [[t] for t in tasks]

        parents_map: dict[int, list[int]] = signals.get("parents") or {}
        kg_map: dict[int, dict[int, int]] = signals.get("kg_entities") or {}
        task_by_id = {int(t["id"]): t for t in tasks}
        all_ids = list(task_by_id.keys())

        # 1. Build undirected DAG connected components (depends_on + followup_of)
        undir: dict[int, set[int]] = {tid: set() for tid in all_ids}
        children_map: dict[int, list[int]] = {tid: [] for tid in all_ids}
        for tid in all_ids:
            for pid in parents_map.get(tid) or []:
                if pid in undir and pid != tid:
                    undir[tid].add(pid)
                    undir[pid].add(tid)
                    children_map[pid].append(tid)

        visited: set[int] = set()
        components: list[list[int]] = []
        for tid in all_ids:
            if tid in visited:
                continue
            comp: list[int] = []
            stack = [tid]
            visited.add(tid)
            while stack:
                cur = stack.pop()
                comp.append(cur)
                for nb in undir[cur]:
                    if nb not in visited:
                        visited.add(nb)
                        stack.append(nb)
            # Topological sort (parent -> child) within the component
            comp_set = set(comp)
            indeg = {x: sum(1 for p in (parents_map.get(x) or []) if p in comp_set) for x in comp}
            ready = sorted([x for x in comp if indeg[x] == 0])
            ordered_comp: list[int] = []
            while ready:
                x = ready.pop(0)
                ordered_comp.append(x)
                for ch in sorted(children_map.get(x) or []):
                    if ch in indeg:
                        indeg[ch] -= 1
                        if indeg[ch] == 0:
                            ready.append(ch)
                            ready.sort()
            # Append any cycle leftovers deterministically
            if len(ordered_comp) < len(comp):
                seen_o = set(ordered_comp)
                ordered_comp.extend(sorted(x for x in comp if x not in seen_o))
            components.append(ordered_comp)

        # 2. Order components by greedy KG entity affinity chaining (breaking ties by max priority)
        comp_kg: list[dict[int, int]] = []
        comp_prio: list[tuple[int, int, int]] = []
        for comp in components:
            merged: dict[int, int] = {}
            for tid in comp:
                for nid, w in (kg_map.get(tid) or {}).items():
                    merged[nid] = max(merged.get(nid, 0), w)
            comp_kg.append(merged)
            max_p = max(int(task_by_id[tid].get("priority") or 0) for tid in comp)
            comp_prio.append((max_p, len(comp), -min(comp)))

        remaining = list(range(len(components)))
        remaining.sort(key=lambda idx: comp_prio[idx], reverse=True)
        ordered_groups: list[list[dict[str, Any]]] = []
        cur_idx = remaining.pop(0)
        ordered_groups.append([task_by_id[tid] for tid in components[cur_idx]])

        while remaining:
            cur_ent = comp_kg[cur_idx]
            best_pos = 0
            best_key: tuple[int, tuple[int, int, int]] = (-1, (-1, -1, -1))
            for pos, cand_idx in enumerate(remaining):
                cand_ent = comp_kg[cand_idx]
                overlap = 0
                if cur_ent and cand_ent:
                    for nid, w in cur_ent.items():
                        cw = cand_ent.get(nid)
                        if cw:
                            overlap += min(w, cw)
                cand_key = (overlap, comp_prio[cand_idx])
                if cand_key > best_key:
                    best_key = cand_key
                    best_pos = pos
            cur_idx = remaining.pop(best_pos)
            ordered_groups.append([task_by_id[tid] for tid in components[cur_idx]])

        return ordered_groups

    def _batch_tasks_by_budget(self, tasks: list[dict[str, Any]], char_budget: int | None = None) -> list[list[dict[str, Any]]]:
        """Partition 100% of verified tasks into context-safe batches grouped by DAG lineage + KG affinity."""
        budget = max(4000, int(char_budget or self._batch_char_budget()))
        groups = self._group_and_order_tasks(tasks)
        batches: list[list[dict[str, Any]]] = []
        cur: list[dict[str, Any]] = []
        cur_chars = 0

        def _entry_len(t: dict[str, Any]) -> int:
            return len(str(t.get("title") or "")) + len(str(t.get("result") or "")) + 80

        for grp in groups:
            grp_len = sum(_entry_len(t) for t in grp)
            if cur and cur_chars + grp_len > budget and grp_len <= budget:
                batches.append(cur)
                cur = []
                cur_chars = 0
            for t in grp:
                elen = _entry_len(t)
                if cur and cur_chars + elen > budget:
                    batches.append(cur)
                    cur = []
                    cur_chars = 0
                cur.append(t)
                cur_chars += elen
        if cur:
            batches.append(cur)
        return batches

    def _review_all_tasks(self, tasks: list[dict[str, Any]]) -> str:
        """Stage 0: Review EVERY verified task in dynamic context-safe batches so zero work is missed."""
        if not tasks or self.llm is None or not hasattr(self.llm, "chat"):
            return ""
        from concurrent.futures import ThreadPoolExecutor, as_completed
        from ..llm import LLMConnectionError

        batches = self._batch_tasks_by_budget(tasks)
        self._batch_count = len(batches)
        self._emit(
            "review_corpus",
            f"Stage 0: Reviewing all {len(tasks)} verified task(s) across {len(batches)} batch(es)...",
        )
        batch_sys = (
            "You are a meticulous Research Synthesizer preparing a complete inventory for an academic paper.\n"
            "You MUST review EVERY task in the batch below — do not skip any task.\n"
            "Produce a dense, structured digest preserving:\n"
            "1. Key theorems, lemmas, closed-form formulas, exact constants, and bounds.\n"
            "2. Novel algorithms, constructions, and formal specifications.\n"
            "3. Concrete benchmark numbers, scaling results, and empirical measurements.\n"
            "4. Falsified claims, counterexamples, negative findings, and caveats.\n"
            "5. Verified bibliographic citations (authors, year, title, arXiv/DOI/venue).\n"
            "Cite source task IDs as [#id] for traceability (the final paper author will strip them)."
        )

        def _summarize_batch(idx_batch: tuple[int, list[dict[str, Any]]]) -> tuple[int, str, list[int], str | None]:
            b_idx, batch = idx_batch
            tids = [int(t["id"]) for t in batch]
            blocks = [
                f"### Task #{t['id']}: {t['title']}\n{t['result']}"
                for t in batch
            ]
            user_msg = (
                f"Research Question: {self.question or 'See tasks'}\n"
                f"Batch {b_idx}/{len(batches)} covering {len(batch)} verified task(s) "
                f"({', '.join(f'#{i}' for i in tids)}):\n\n" + "\n\n---\n\n".join(blocks)
            )
            try:
                digest = self._call_llm_with_retry(
                    self.llm.chat,
                    [
                        {"role": "system", "content": batch_sys},
                        {"role": "user", "content": user_msg},
                    ],
                    stage="review_corpus",
                    label=f"Stage 0 batch {b_idx}/{len(batches)}",
                    max_tokens=self.max_output_tokens,
                    temperature=self._llm_temp(0.1),
                )
            except LLMConnectionError as exc:
                if exc.is_fatal_auth_or_quota:
                    raise
                err_msg = f"{type(exc).__name__}: {str(exc)[:180]}"
                log.warning("paper-agent Stage 0 batch %d/%d failed after retries (%s)", b_idx, len(batches), err_msg)
                self._emit(
                    "review_corpus",
                    f"Batch {b_idx}/{len(batches)} failed after retries ({err_msg}); preserving other batches",
                )
                return b_idx, "", tids, err_msg
            except Exception as exc:  # noqa: BLE001
                err_msg = f"{type(exc).__name__}: {str(exc)[:180]}"
                log.warning("paper-agent Stage 0 batch %d/%d failed (%s)", b_idx, len(batches), err_msg)
                self._emit(
                    "review_corpus",
                    f"Batch {b_idx}/{len(batches)} failed ({err_msg}); preserving other batches",
                )
                return b_idx, "", tids, err_msg
            tid_summary = ", ".join(f"#{i}" for i in tids)
            self._emit(
                "review_corpus",
                f"Reviewed batch {b_idx}/{len(batches)} ({len(batch)} task(s): {tid_summary})",
            )
            return b_idx, (digest or "").strip(), tids, None

        workers = min(self.thread_num, max(1, len(batches)))
        results: list[tuple[int, str, list[int], str | None]] = []
        if workers == 1:
            for item in enumerate(batches, 1):
                results.append(_summarize_batch(item))
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                future_map = {pool.submit(_summarize_batch, item): item[0] for item in enumerate(batches, 1)}
                for fut in as_completed(future_map):
                    results.append(fut.result())

        results.sort(key=lambda x: x[0])
        parts: list[str] = []
        batch_records: list[dict[str, Any]] = []
        succeeded_batches = 0
        failed_batches = 0
        for (b_idx, text, tids, err_msg), batch in zip(results, batches):
            if err_msg is None:
                succeeded_batches += 1
                self.reviewed_task_ids.update(tids)
                if text:
                    parts.append(f"## Batch {b_idx} (Tasks {', '.join(f'#{i}' for i in tids)})\n{text}")
            else:
                failed_batches += 1
                fallback_lines = "\n".join(
                    f"- [#{t['id']}] {t['title']}: {(t.get('preview') or '')[:160]}"
                    for t in batch
                )
                parts.append(
                    f"## Batch {b_idx} (Tasks {', '.join(f'#{i}' for i in tids)} — digest unavailable; inspect via `read_task_results`)\n"
                    f"{fallback_lines}"
                )
            rec: dict[str, Any] = {
                "batch": b_idx,
                "task_count": len(batch),
                "task_ids": tids,
                "titles": [str(t.get("title") or "") for t in batch],
                "input_chars": sum(len(str(t.get("result") or "")) for t in batch),
                "digest_chars": len(text),
                "digest": text,
            }
            if err_msg is not None:
                rec["error"] = err_msg
            batch_records.append(rec)

        if succeeded_batches == 0:
            raise RuntimeError(f"All {len(batches)} Stage 0 corpus review batch(es) failed.")

        self.stage0_batches = batch_records
        self._write_metadata_file(
            "stage0_batches.json",
            json.dumps(
                {
                    "total_tasks": len(tasks),
                    "batch_count": len(batches),
                    "succeeded_batches": succeeded_batches,
                    "failed_batches": failed_batches,
                    "char_budget": self._batch_char_budget(),
                    "batches": batch_records,
                },
                indent=2,
            )
            + "\n",
        )
        combined = "\n\n".join(parts)

        # If combined digest still exceeds our target budget, run one recursive reduce pass so
        # the authoring loop starts with a context-safe master digest covering all 100% of tasks.
        max_digest_chars = self._batch_char_budget()
        if len(combined) > max_digest_chars:
            self._emit(
                "review_corpus",
                f"Consolidating {len(batches)} batch digests ({len(combined):,} chars) into master digest...",
            )
            try:
                consolidated = self._call_llm_with_retry(
                    self.llm.chat,
                    [
                        {
                            "role": "system",
                            "content": (
                                "Consolidate the batch digests below into one unified, deduplicated Master Research Digest "
                                "covering EVERY major finding, theorem, formula, algorithm, benchmark table, falsification, "
                                "and verified citation across all batches. Preserve exact numbers and formulas; drop repetition.\n"
                                "At the end, append a compact '## Mandatory Coverage Checklist' listing every distinct theorem, "
                                "exact crossover/threshold constant, falsification/refutation, detector/diagnostic, and benchmark "
                                "family with its source [#id] tag so no branch or quantitative result is lost during drafting."
                            ),
                        },
                        {"role": "user", "content": combined},
                    ],
                    stage="review_corpus",
                    label="Stage 0 master digest consolidation",
                    max_tokens=self.max_output_tokens,
                    temperature=self._llm_temp(0.1),
                )
                combined = (consolidated or combined[:max_digest_chars]).strip()
            except Exception as exc:  # noqa: BLE001
                log.warning(
                    "paper-agent Stage 0 consolidation failed (%s); keeping truncated combined batch digests",
                    exc,
                )
                self._emit(
                    "review_corpus",
                    f"Master digest consolidation failed ({type(exc).__name__}); preserving truncated batch digests",
                )
                combined = combined[:max_digest_chars].rsplit("\n", 1)[0].rstrip()

        self.corpus_digest = combined
        if combined:
            self._write_metadata_file("corpus_digest.md", combined + "\n")
        # Harvest any newly surfaced references from the full corpus digest
        extra_refs = _extract_references(combined)
        if extra_refs:
            seen = {r.strip().lower() for r in self.source_refs}
            for r in extra_refs:
                if r.strip().lower() not in seen:
                    seen.add(r.strip().lower())
                    self.source_refs.append(r)
        fail_note = f" ({failed_batches} batch(es) fell back to task index)" if failed_batches else ""
        self._emit(
            "review_corpus",
            f"Completed review of {len(self.reviewed_task_ids)}/{len(tasks)} verified task(s){fail_note} "
            f"({len(self.corpus_digest):,} char master digest)",
        )
        return self.corpus_digest

    def _build_kg_structural_brief(self, max_chars: int = 16000) -> str:
        """Build a compact Knowledge Graph Structural Brief (contradictions, cross-task bridges, proof/benchmark links, canonical symbols)."""
        if self.store is None or not hasattr(self.store, "query_kg"):
            return ""
        try:
            stats = self.store.kg_stats() if hasattr(self.store, "kg_stats") else {}
        except Exception:  # noqa: BLE001
            stats = {}
        total_nodes = int((stats or {}).get("nodes") or 0)
        total_edges = int((stats or {}).get("edges") or 0)
        if total_nodes == 0 and total_edges == 0:
            return ""

        sections: list[str] = []
        by_kind = (stats or {}).get("by_kind") or {}
        by_rel = (stats or {}).get("by_relation") or {}
        kind_str = ", ".join(f"{k}={v}" for k, v in sorted(by_kind.items()))
        rel_str = ", ".join(f"{k}={v}" for k, v in sorted(by_rel.items(), key=lambda x: -x[1]))
        sections.append(
            f"Graph totals: {total_nodes} nodes ({kind_str or 'n/a'}), {total_edges} edges ({rel_str or 'n/a'})."
        )

        def _extract_triples(relation: str, limit: int) -> list[str]:
            try:
                res = self.store.query_kg(relation=relation, limit=limit)
            except TypeError:
                return []
            except Exception:  # noqa: BLE001
                return []
            seen: set[tuple[str, str]] = set()
            lines: list[str] = []
            for node in (res or {}).get("nodes") or []:
                src_label = f"{node.get('kind', '')}:{node.get('name', '')}".strip(":")
                for edge in node.get("outgoing") or []:
                    if str(edge.get("relation") or "").upper() != relation.upper():
                        continue
                    dst_label = f"{edge.get('target_kind', '')}:{edge.get('target', '')}".strip(":")
                    key = (src_label.lower(), dst_label.lower())
                    if key in seen:
                        continue
                    seen.add(key)
                    detail = str(edge.get("detail") or "").strip()
                    tid = edge.get("task_id")
                    tid_tag = f" [#{tid}]" if tid is not None else ""
                    det_tag = f" — {detail[:120]}" if detail else ""
                    lines.append(f"- {src_label} --[{relation}]--> {dst_label}{det_tag}{tid_tag}")
                    if len(lines) >= limit:
                        return lines
            return lines

        contradictions = _extract_triples("CONTRADICTS", 25)
        if contradictions:
            sections.append(
                f"### Explicit Contradictions / Refutations ({len(contradictions)} shown — ensure all major conflicts are resolved or noted):\n"
                + "\n".join(contradictions)
            )

        # Deterministic cross-task bridges, contradiction chains, and theory-vs-empirical coverage
        # Placed ahead of bulk symbol/proof lists so high-signal cross-branch synthesis is never starved.
        n_bridges = 0
        if hasattr(self.store, "kg_cross_task_bridges"):
            try:
                try:
                    br = self.store.kg_cross_task_bridges(limit=10, max_hops=self.kg_hops) or {}
                except TypeError:
                    br = self.store.kg_cross_task_bridges(limit=10) or {}
            except Exception:  # noqa: BLE001
                br = {}
            shared = br.get("shared_bridges") or []
            n_bridges = len(shared)
            if shared:
                lines = [
                    f"- {b['hub']} (spans {b['task_count']} tasks): connects {', '.join(b['linked'])}"
                    for b in shared
                ]
                sections.append(
                    f"### Cross-Task Shared-Formula / Shared-Assumption Bridges ({len(shared)} shown — synthesize these cross-branch links):\n"
                    + "\n".join(lines)
                )
            c_chains = br.get("contradiction_chains") or []
            if c_chains:
                lines = [
                    f"- {c['chain']}" + (f" — {c['detail']}" if c.get("detail") else "")
                    for c in c_chains
                ]
                sections.append(
                    f"### Contradiction Propagation Chains ({len(c_chains)} shown — trace downstream impact):\n"
                    + "\n".join(lines)
                )
            tve = br.get("theory_vs_empirical") or {}
            if tve:
                both_c = int(tve.get("both_count") or 0)
                th_c = int(tve.get("theory_only_count") or 0)
                emp_c = int(tve.get("empirical_only_count") or 0)
                if both_c or th_c or emp_c:
                    both_ex = ", ".join(tve.get("both_examples") or [])
                    th_ex = ", ".join(tve.get("theory_only_examples") or [])
                    sections.append(
                        f"### Theory-vs-Empirical Coverage: both proved & benchmarked={both_c}"
                        + (f" ({both_ex})" if both_ex else "")
                        + f"; theory-only={th_c}"
                        + (f" ({th_ex})" if th_ex else "")
                        + f"; empirical-only={emp_c}."
                    )

        proves = _extract_triples("PROVES", 15)
        if proves:
            sections.append(f"### Key Proof Links (PROVES, {len(proves)} shown):\n" + "\n".join(proves))

        benchmarks = _extract_triples("BENCHMARKS", 15)
        if benchmarks:
            sections.append(f"### Key Empirical Benchmarks (BENCHMARKS, {len(benchmarks)} shown):\n" + "\n".join(benchmarks))

        try:
            sym_res = self.store.query_kg(kind="Symbol", limit=60)
            sym_nodes = list((sym_res or {}).get("nodes") or [])
            sym_nodes.sort(
                key=lambda n: len(n.get("incoming") or []) + len(n.get("outgoing") or []),
                reverse=True,
            )
            sym_lines: list[str] = []
            for n in sym_nodes[:25]:
                name = str(n.get("name") or "").strip()
                summ = str(n.get("summary") or "").strip()
                deg = len(n.get("incoming") or []) + len(n.get("outgoing") or [])
                if name:
                    sym_lines.append(f"- `{name}` (deg={deg}): {summ[:120]}" if summ else f"- `{name}` (deg={deg})")
            if sym_lines:
                sections.append(
                    f"### Canonical Symbols (top {len(sym_lines)} by graph degree — keep notation consistent):\n"
                    + "\n".join(sym_lines)
                )
        except Exception:  # noqa: BLE001
            pass

        brief = "\n\n".join(sections)
        if len(brief) > max_chars:
            cut = brief[: max_chars - 36].rsplit("\n", 1)[0].rstrip()
            brief = cut + "\n... (use `query_graph` for more)"
        self._write_metadata_file("kg_structural_brief.md", brief + "\n")
        self._emit(
            "kg_brief",
            f"Compiled Knowledge Graph structural brief ({total_nodes} nodes, {total_edges} edges, "
            f"{len(contradictions)} contradiction(s), {n_bridges} bridge(s), {len(brief):,} chars)",
        )
        return brief

    def _synthesize_cross_task_links(self, tasks: list[dict[str, Any]], kg_brief: str) -> str:
        """Stage 0.5: Synthesize unifying principles, cross-branch constraints, and a thesis spine before outlining."""
        if (
            self.llm is None
            or not hasattr(self.llm, "chat")
            or len(tasks) < 3
            or (not self.corpus_digest and not kg_brief)
        ):
            return ""
        self._emit("synthesize_links", "Stage 0.5: Discovering cross-branch links, unifying invariants, and thesis spine...")
        sys_prompt = (
            "You are a Senior Research Strategist synthesizing a multi-agent research run BEFORE a paper is outlined.\n"
            "Do NOT repeat task-by-task summaries. Your sole job is to uncover deeper cross-branch connections and "
            "propose a sharp, argument-driven synthesis memo with exactly four concise sections:\n"
            "1. **Thesis Spine**: One overarching scientific thesis (2–3 sentences) and 3–4 cross-cutting insights "
            "that organize the paper as a unified argument rather than a branch-by-branch catalog.\n"
            "2. **Unifying Mathematical / Algorithmic Invariants**: Identify shared mechanisms, trade-offs, or "
            "structural laws that explain multiple separate branches simultaneously (citing source [#id] tags).\n"
            "3. **Cross-Branch Constraints & Contradiction Propagation**: Using the KG shared-symbol bridges and "
            "contradiction chains, explain where a theorem/bound in one branch constrains, refutes, or explains "
            "empirical behavior in another.\n"
            "4. **Canonical Theory-vs-Experiment Ledger**: Reconcile counting/notation conflicts across tasks and "
            "explicitly separate executed empirical measurements from analytic projections or open gaps."
        )
        user_parts = [f"Research Question: {self.question or 'See corpus digest'}"]
        if self.corpus_digest:
            user_parts.append(f"=== STAGE 0 MASTER DIGEST ===\n{self.corpus_digest[:28000]}")
        if kg_brief:
            user_parts.append(f"=== KNOWLEDGE GRAPH STRUCTURAL BRIEF ===\n{kg_brief[:16000]}")
        try:
            memo = (
                self._call_llm_with_retry(
                    self.llm.chat,
                    [
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": "\n\n".join(user_parts)},
                    ],
                    stage="synthesize_links",
                    label="Stage 0.5 cross-task synthesis",
                    max_tokens=self.max_output_tokens,
                    temperature=self._llm_temp(0.2),
                )
                or ""
            ).strip()
        except Exception as exc:  # noqa: BLE001
            log.warning("paper-agent Stage 0.5 cross-task synthesis failed (%s); continuing", exc)
            self._emit("synthesize_links", f"Stage 0.5 synthesis error ({type(exc).__name__}: {str(exc)[:140]}); continuing")
            return ""
        if len(memo) > 24000:
            memo = memo[:23960].rsplit("\n", 1)[0].rstrip() + "\n... (truncated)"
        self.synthesis_memo = memo
        if memo:
            self._write_metadata_file("synthesis_memo.md", memo + "\n")
            self._emit("synthesize_links", f"Compiled Stage 0.5 Cross-Task Synthesis Memo ({len(memo):,} chars)")
        return memo

    @staticmethod
    def _clean_outline_blueprint(text: str) -> str:
        """Strip leaked reasoning preamble before the first Markdown heading and validate structure."""
        raw = (text or "").strip()
        if not raw:
            return ""
        # Strip any chain-of-thought preamble before the first top-level `# ` or `## ` heading
        m = re.search(r"(?m)^#{1,2}\s+\S", raw)
        if m and m.start() > 0:
            raw = raw[m.start() :].strip()
        # Reject leaked reasoning-model scratchpad outputs (even when they contain headings)
        low = raw.lower()
        if low.startswith(("we need ", "let's ", "i need to ", "first, we ")):
            return ""
        scratchpad_hits = re.findall(
            r"(?im)^(?:need (?:include|dedicated|ensure|produce|incorporate|address|return)|"
            r"could group but|maybe \d+\.\d+|wait,\s|let me (?:check|verify|outline|revise))",
            raw,
        )
        if len(scratchpad_hits) >= 2:
            return ""
        h2_count = len(re.findall(r"(?m)^##\s+\S", raw))
        h3_count = len(re.findall(r"(?m)^###\s+\S", raw))
        if h2_count < 2 and h3_count < 2:
            return ""
        return raw

    def _build_deep_outline_blueprint(self, tasks: list[dict[str, Any]], kg_brief: str) -> str:
        """Stage 0.75: Multi-pass Outline Architect + Critic loop to build a deep hierarchical blueprint."""
        if (
            self.llm is None
            or not hasattr(self.llm, "chat")
            or len(tasks) < 3
            or (not self.corpus_digest and not kg_brief and not self.synthesis_memo)
        ):
            return ""

        self._emit(
            "outline_blueprint",
            f"Stage 0.75: Building deep hierarchical outline blueprint ({self.outline_passes} pass(es))...",
        )
        architect_sys = (
            "You are a Senior Academic Paper Architect designing a complete, tightly structured hierarchical blueprint "
            "BEFORE a single paragraph of prose is written.\n"
            "Start IMMEDIATELY with `# <Proposed Scholarly Title>` (no preamble or meta-commentary).\n"
            "Produce a clean Markdown blueprint covering the ENTIRE paper from `## 1. Introduction` through `## Conclusion`:\n"
            "1. **Focused Main Body + Appendices:** Plan 5 to 6 core numbered `##` Main Body sections (`## 1. Introduction`, "
            "canonical definitions & symbol table, core theorems/constructions, headline canonical benchmark, `## Conclusion`), "
            "followed by 1 to 3 `## Appendix A: ...`, `## Appendix B: ...` sections for secondary engine stress tests, "
            "peripheral prior-art branches, and detailed instrumentation/falsification ledgers so the central contribution is "
            "never buried while every verified branch has an explicit home. NEVER create internal workflow meta-sections such as "
            "`Mandatory Coverage Checklist`, `Citation Verification`, `Execution Status`, or `Sandbox Failures`.\n"
            "2. **Symbol Disjointness:** In §2 (Definitions), explicitly assign disjoint, subscripted symbols to every distinct "
            "metric/oracle/ratio (never overload one bare symbol across incompatible definitions) and enforce those exact symbols "
            "across every subsection.\n"
            "3. Under EVERY body/appendix section, 3 to 5 numbered `###` subsections (e.g. `### 2.1 ...`, `### A.1 ...`).\n"
            "4. Under EVERY `###` subsection, write 4–5 concise bullet points (1–2 lines each — dense, NOT verbose prose):\n"
            "   - **Claims / Theorems:** exact theorem names, asymptotic constants, and proof strategy.\n"
            "   - **Equations (`$$...$$`):** key formulas to derive/display (use `$`/`$$`, never `\\[`).\n"
            "   - **Tables / Pseudocode:** concrete table columns or algorithm specs.\n"
            "   - **Contradictions / Scope:** falsified claims or caveats to resolve.\n"
            "   - **Source Tasks:** `[#id]` tags grounding this subsection.\n"
            "Keep the total blueprint crisp (~8,000–14,000 chars) so ALL sections through `## Conclusion` are completed "
            "without truncation while ensuring every major branch, exact constant, and KG contradiction/bridge has a home."
        )
        context_parts = [f"Research Question: {self.question or 'See corpus digest'}"]
        if self.synthesis_memo:
            context_parts.append(f"=== STAGE 0.5 SYNTHESIS MEMO ===\n{self.synthesis_memo[:16000]}")
        if kg_brief:
            context_parts.append(f"=== KNOWLEDGE GRAPH STRUCTURAL BRIEF ===\n{kg_brief[:16000]}")
        if self.corpus_digest:
            context_parts.append(f"=== STAGE 0 MASTER DIGEST ===\n{self.corpus_digest[:32000]}")
        shared_context = "\n\n".join(context_parts)

        try:
            raw_bp = (
                self._call_llm_with_retry(
                    self.llm.chat,
                    [
                        {"role": "system", "content": architect_sys},
                        {"role": "user", "content": shared_context},
                    ],
                    stage="outline_blueprint",
                    label="Stage 0.75 outline pass 1",
                    max_tokens=self.max_output_tokens,
                    reasoning_effort="low",
                    temperature=self._llm_temp(0.2),
                )
                or ""
            ).strip()
        except Exception as exc:  # noqa: BLE001
            log.warning("paper-agent Stage 0.75 outline pass 1 failed (%s); continuing", exc)
            self._emit("outline_blueprint", f"Stage 0.75 pass 1 error ({type(exc).__name__}: {str(exc)[:140]}); skipping blueprint")
            return ""

        blueprint = self._clean_outline_blueprint(raw_bp)
        if not blueprint:
            log.warning("paper-agent Stage 0.75 outline pass 1 produced unstructured/scratchpad output; skipping blueprint")
            return ""

        critique_log: list[str] = [f"# Stage 0.75 Iterative Outline Refinement ({self.outline_passes} pass(es))"]
        critique_log.append(f"## Pass 1 Draft Blueprint ({len(blueprint):,} chars)\n\n{blueprint}")

        critic_sys = (
            "You are a ruthless Area Chair / Outline Critic auditing a paper's hierarchical blueprint BEFORE drafting.\n"
            "Compare the Draft Blueprint against the Stage 0 Master Digest (Mandatory Coverage Checklist), "
            "the Knowledge Graph Structural Brief (contradictions + cross-task bridges), and the Synthesis Memo.\n"
            "Write a CONCISE, bulleted critique (under 4,000 chars) listing only concrete, actionable gaps:\n"
            "1. **Missing Branches / Constructions / Constants**: any theorem, algorithm, exact constant, or benchmark "
            "family omitted or buried without its own `###` subsection.\n"
            "2. **Unresolved Contradictions / KG Bridges**: any `CONTRADICTS` refutation or shared-symbol bridge lacking "
            "an explicit home.\n"
            "3. **Incomplete / Truncated / Shallow Sections**: flag any missing sections (e.g. if Conclusion is cut off) "
            "or subsections missing specific equations, tables, or `[#id]` tags.\n"
            "If the blueprint already covers all major branches, exact constants, KG contradictions/bridges, and planned "
            "tables/equations with NO significant gaps, respond with `APPROVED` on the first line so drafting can begin immediately."
        )
        deepen_sys = (
            "You are the Senior Academic Paper Architect revising and deepening the hierarchical outline blueprint.\n"
            "Start IMMEDIATELY with `# <Scholarly Title>` (NO preamble, NO thinking monologue).\n"
            "Address EVERY point in the Outline Critic's review below while keeping the full blueprint crisp and COMPLETE "
            "from `## 1. Introduction` all the way through `## Conclusion` (~10,000–16,000 chars total, 1–2 lines per bullet).\n"
            "Use `##` for top-level sections, `###` for subsections, and `$`/`$$` for math. Return ONLY the clean Markdown blueprint."
        )

        for p_idx in range(2, self.outline_passes + 1):
            try:
                self._emit(
                    "outline_blueprint",
                    f"Stage 0.75: Outline critique & deepening pass {p_idx}/{self.outline_passes}...",
                )
                critique = (
                    self._call_llm_with_retry(
                        self.llm.chat,
                        [
                            {"role": "system", "content": critic_sys},
                            {
                                "role": "user",
                                "content": (
                                    f"{shared_context}\n\n"
                                    f"=== CURRENT OUTLINE BLUEPRINT (PASS {p_idx - 1}) ===\n{blueprint}"
                                ),
                            },
                        ],
                        stage="outline_blueprint",
                        label=f"Stage 0.75 pass {p_idx}/{self.outline_passes} critique",
                        max_tokens=self.max_output_tokens,
                        reasoning_effort="low",
                        temperature=self._llm_temp(0.2),
                    )
                    or ""
                ).strip()
                if not critique:
                    break
                critique_log.append(f"## Pass {p_idx} Outline Critique\n\n{critique}")
                first_line = critique.splitlines()[0].strip().strip("*`# ").upper()
                if first_line == "APPROVED" or first_line.startswith("APPROVED:") or first_line.startswith("APPROVED —"):
                    self._emit(
                        "outline_blueprint",
                        f"Stage 0.75: Outline Critic approved blueprint on pass {p_idx}/{self.outline_passes} (early stop)",
                    )
                    break

                self._emit(
                    "outline_blueprint",
                    f"Stage 0.75: Pass {p_idx}/{self.outline_passes} critique complete ({len(critique):,} chars); revising blueprint...",
                )
                raw_revised = (
                    self._call_llm_with_retry(
                        self.llm.chat,
                        [
                            {"role": "system", "content": deepen_sys},
                            {
                                "role": "user",
                                "content": (
                                    f"=== CURRENT OUTLINE BLUEPRINT ===\n{blueprint}\n\n"
                                    f"=== OUTLINE CRITIQUE (PASS {p_idx}) ===\n{critique}"
                                ),
                            },
                        ],
                        stage="outline_blueprint",
                        label=f"Stage 0.75 pass {p_idx}/{self.outline_passes} revision",
                        max_tokens=self.max_output_tokens,
                        reasoning_effort="low",
                        temperature=self._llm_temp(0.2),
                    )
                    or ""
                ).strip()
                cleaned_revised = self._clean_outline_blueprint(raw_revised)
                if cleaned_revised:
                    blueprint = cleaned_revised
                    critique_log.append(f"## Pass {p_idx} Deepened Blueprint ({len(blueprint):,} chars)\n\n{blueprint}")
                else:
                    log.warning(
                        "paper-agent Stage 0.75 outline pass %d produced unstructured/leaked output; keeping previous blueprint",
                        p_idx,
                    )
            except Exception as exc:  # noqa: BLE001
                log.warning("paper-agent Stage 0.75 outline pass %d failed (%s); keeping previous blueprint", p_idx, exc)
                self._emit(
                    "outline_blueprint",
                    f"Stage 0.75 pass {p_idx}/{self.outline_passes} error ({type(exc).__name__}: {str(exc)[:140]}); keeping previous blueprint",
                )
                break

        if len(blueprint) > 48000:
            blueprint = blueprint[:47960].rsplit("\n", 1)[0].rstrip() + "\n... (truncated)"
        self.outline_blueprint = blueprint
        self._write_metadata_file("outline_critique.md", "\n\n---\n\n".join(critique_log).strip() + "\n")
        self._write_outline_metadata()
        self._emit(
            "outline_blueprint",
            f"Compiled deep hierarchical outline blueprint ({len(blueprint):,} chars across {self.outline_passes} pass(es))",
        )
        return blueprint

    def _run_independent_reviewer(self, audit: dict[str, Any], kg_brief: str) -> str:
        """Run a fresh-context, stateless Reviewer #2 referee pass on the assembled manuscript."""
        if self.llm is None or not hasattr(self.llm, "chat"):
            return ""
        rendered = self.manuscript.render()
        if not rendered.strip():
            return ""
        self._emit("critique", "Running fresh-context Independent Reviewer #2 referee pass...")
        referee_sys = (
            "You are an independent, ruthless External Reviewer #2 (Conference Area Chair) seeing this completed "
            "manuscript for the FIRST time with ZERO prior authoring context.\n"
            "Audit the manuscript rigorously and produce a concise, numbered **Referee Report** (max ~4,000 chars) covering:\n"
            "1. **Convention, Symbol Disjointness, Bound & Arithmetic Consistency**: verify that distinct metrics/ratios use "
            "strictly disjoint symbols (flag any bare symbol overloaded across incompatible definitions), that every formula/number "
            "in the Abstract, Conclusion, and tables matches the EXACT canonical convention from §2 (never mixing excluded/included "
            "or asymptotic/exact, and keeping conditional vs. unconditional proof status identical in Abstract and Conclusion), "
            "and check that NO empirical table entry violates a proved upper/lower bound in the paper.\n"
            "2. **Edge-Case, Hypothesis & Proof Rigor**: stress-test every theorem and heuristic/algorithm claim on minimal "
            "boundary instances (single-step moves, N=1/2, positive vs. zero costs, generated vs. expanded nodes) to catch "
            "hidden assumption bugs (e.g. inadmissible heuristics under mismatched edge weights) and check that primary "
            "algorithms / exact-enumeration certificates include explicit preconditions and pseudocode.\n"
            "3. **Overclaims, Missing Branches & Unresolved Contradictions**: flag any overclaim in Abstract/Conclusion, "
            "and cross-check against the Stage 0 Mandatory Coverage Checklist and KG Structural Brief.\n"
            "4. **Citation, Notation & Formatting Integrity**: flag mismatched symbols, uncited references, or missing citations.\n"
            "For every defect, cite the exact section heading and concrete fix required. If no defects exist, say `NO DEFECTS`."
        )
        checklist = ""
        if self.corpus_digest:
            m_chk = re.search(r"(?im)^##\s+Mandatory Coverage Checklist[\s\S]*$", self.corpus_digest)
            checklist = m_chk.group(0)[:6000] if m_chk else self.corpus_digest[-4000:]
        user_parts = [
            f"=== PROGRAMMATIC AUDIT SUMMARY ===\n{json.dumps(audit, indent=2)}",
            f"=== ASSEMBLED MANUSCRIPT ===\n{rendered[:200000]}",
        ]
        if kg_brief:
            user_parts.append(f"=== KNOWLEDGE GRAPH STRUCTURAL BRIEF ===\n{kg_brief[:12000]}")
        if checklist:
            user_parts.append(f"=== STAGE 0 MANDATORY COVERAGE CHECKLIST ===\n{checklist}")
        try:
            report = (
                self._call_llm_with_retry(
                    self.llm.chat,
                    [
                        {"role": "system", "content": referee_sys},
                        {"role": "user", "content": "\n\n".join(user_parts)},
                    ],
                    stage="critique",
                    label="Independent Reviewer #2",
                    max_tokens=self.max_output_tokens,
                    reasoning_effort="low",
                    temperature=self._llm_temp(0.15),
                )
                or ""
            ).strip()
        except Exception as exc:  # noqa: BLE001
            log.warning("paper-agent independent Reviewer #2 call failed (%s); falling back to in-context critique", exc)
            return ""
        # Strip leaked thinking monologue if the model emitted a structured report after it, and cap size
        # so a long reasoning trace never floods the author's critique-turn context window.
        if report:
            m_hdr = re.search(r"(?m)^(?:#{1,3}\s+.*(?:Referee|Defect|Review)|1\.\s+\*\*)", report)
            if m_hdr and m_hdr.start() > 0 and report[: m_hdr.start()].lstrip().lower().startswith(("we need", "let's", "let me")):
                report = report[m_hdr.start() :].strip()
            if len(report) > 8000:
                report = report[:7960].rsplit("\n", 1)[0].rstrip() + "\n... (truncated to fit critique context)"
        return report

    def run(self) -> str:
        """Execute the multi-turn agentic paper creation loop."""
        if not self.report_text.strip():
            return "# Research Paper\n\nNo report content provided."

        if self.llm is None:
            has_llm = False
        elif hasattr(self.llm, "has_live_api_key"):
            has_llm = bool(self.llm.has_live_api_key())
        else:
            has_llm = hasattr(self.llm, "chat_tools")

        if not has_llm or self.llm is None:
            if self.require_llm:
                raise RuntimeError("No live LLM API key configured for paper generation.")
            self._emit("deterministic", "No LLM API key configured; running deterministic paper synthesis...")
            res = self._run_deterministic_loop()
            self._emit("done", f"Deterministic paper compiled ({len(res)} chars)")
            return res

        from datetime import datetime, timezone

        run_t0 = time.time()
        started_at = datetime.now(timezone.utc).isoformat()
        tasks = self._verified_tasks_list()
        self._reset_metadata_file("turn_trace.jsonl")
        self._emit("init", f"Indexed {len(tasks)} verified tasks/sections and {len(self.source_refs)} references")

        # Stage 0: Review 100% of verified tasks in dynamic context-safe batches before authoring.
        if hasattr(self.llm, "chat") and tasks:
            try:
                self._review_all_tasks(tasks)
            except Exception as exc:  # noqa: BLE001
                log.warning("paper-agent Stage 0 corpus review failed (%s); continuing with direct tools", exc)
                self._emit(
                    "review_corpus",
                    f"Corpus review error ({type(exc).__name__}: {str(exc)[:160]}); continuing with direct tools",
                )

        toc = "\n".join(f"- [#{t['id']}] {t['title']}" for t in tasks)
        refs_preview = "\n".join(f"- {r}" for r in self.source_refs[:40])

        initial_user_prompt = PAPER_INITIAL_USER_TEMPLATE.format(
            question=self.question or "See report summary",
            summary=self.intro or self.report_text[:1500],
            count=len(tasks),
            toc=toc,
            refs_preview=refs_preview or "(inspect tasks for citations)",
        )
        if self.corpus_digest:
            initial_user_prompt += (
                f"\n\n=== COMPLETE VERIFIED CORPUS REVIEW (all {len(self.reviewed_task_ids)}/{len(tasks)} tasks reviewed) ===\n"
                f"{self.corpus_digest}\n\n"
                "You have the complete synthesis of ALL verified tasks above so no branch or finding is missed. "
                "Call `set_outline` right away. Then, when drafting core technical, theoretical, and benchmark sections, "
                "call `read_task_results(task_ids=[...])` on the key source tasks so you include full proofs, display-math "
                "equations (`$$...$$`), and complete empirical tables rather than high-level summaries. "
                "Use `arxiv_search` / `web_search` to complete any citation missing full venue/author metadata."
            )

        kg_brief = self._build_kg_structural_brief()
        if kg_brief:
            initial_user_prompt += (
                "\n\n=== KNOWLEDGE GRAPH STRUCTURAL BRIEF ===\n"
                f"{kg_brief}\n\n"
                "Use this structural map to keep canonical `Symbol` notation unified, address explicit `CONTRADICTS` "
                "refutations and their propagation chains, synthesize cross-task shared-formula bridges, and distinguish "
                "formally proved (`PROVES`/`ASSUMES`) vs. empirically benchmarked (`BENCHMARKS`) claims. "
                "Use `query_graph(..., hops=2)` and `find_graph_paths(source, target)` to discover deeper multi-hop "
                "links between concepts, theorems, and formulas across separate branches."
            )

        synthesis_memo = self._synthesize_cross_task_links(tasks, kg_brief)
        if synthesis_memo:
            initial_user_prompt += (
                "\n\n=== STAGE 0.5: CROSS-TASK SYNTHESIS & NOVEL-LINK MEMO ===\n"
                f"{synthesis_memo}\n\n"
                "Organize your `set_outline` around this Thesis Spine rather than a flat task catalog, and include "
                "a Unified Cross-Mechanism Comparison Table synthesizing all major branches on shared axes."
            )

        outline_blueprint = self._build_deep_outline_blueprint(tasks, kg_brief)
        if outline_blueprint:
            initial_user_prompt += (
                "\n\n=== STAGE 0.75: APPROVED DEEP HIERARCHICAL OUTLINE BLUEPRINT ===\n"
                f"{outline_blueprint}\n\n"
                "Follow this approved blueprint closely: call `set_outline` with the matching top-level sections "
                "(and structured `section_plans`), then draft EVERY planned `###` subsection, theorem, `$$...$$` equation, "
                "table, and refutation inside `write_section` (always using `###` / `####` for subsections, NEVER `##`)."
            )

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": resolve_paper_prompt("system")},
            {"role": "user", "content": initial_user_prompt},
        ]

        critique_prompt_sent = False
        outline_nudged = False
        draft_nudged = False
        no_tool_streak = 0
        last_exc: Exception | None = None
        outline_deadline = max(4, self.max_turns // 3)
        draft_deadline = max(outline_deadline + 2, self.max_turns // 2)
        eff_max_tokens: int | None = None
        eff_reasoning: str | None = None

        def _adapt_for_length() -> str:
            nonlocal eff_max_tokens, eff_reasoning
            llm_cfg = getattr(self.llm, "config", None)
            cur_r = eff_reasoning if eff_reasoning is not None else str(getattr(llm_cfg, "reasoning_effort", "") or "")
            cur_m = eff_max_tokens if eff_max_tokens is not None else int(getattr(llm_cfg, "max_output_tokens", 8192) or 8192)
            eff_reasoning = "medium" if cur_r.strip().lower() == "high" else "low"
            eff_max_tokens = min(32_768, max(8192, cur_m) * 2)
            return f"reasoning_effort={eff_reasoning} max_tokens={eff_max_tokens}"

        try:
            for turn in range(1, self.max_turns + 1):
                self.turns_used = turn
                t0 = time.time()
                self._emit("llm_turn", f"Turn {turn}/{self.max_turns}: calling LLM...")
                tool_calls = []
                content = ""
                if hasattr(self.llm, "chat_tools"):
                    try:
                        call_kw: dict[str, Any] = {
                            "max_tokens": eff_max_tokens,
                            "reasoning_effort": eff_reasoning,
                        }
                        if self.temperature is not None:
                            import inspect

                            try:
                                sig = inspect.signature(self.llm.chat_tools)
                                if "temperature" in sig.parameters or any(
                                    p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                                ):
                                    call_kw["temperature"] = self.temperature
                            except (TypeError, ValueError):
                                pass
                        cr = self._call_llm_with_retry(
                            self.llm.chat_tools,
                            messages,
                            PAPER_TOOLS,
                            stage="llm_turn",
                            label=f"Turn {turn}/{self.max_turns}",
                            **call_kw,
                        )
                        content = cr.content or ""
                        tool_calls = cr.tool_calls or []
                    except Exception as tool_exc:
                        log.warning("paper-agent chat_tools failed on turn %d (%s)", turn, tool_exc)
                        if self.manuscript.is_populated():
                            self._complete_pending_sections()
                            break
                        return self._run_staged_llm_loop()
                else:
                    return self._run_staged_llm_loop()

                elapsed = time.time() - t0
                finish = str(getattr(self.llm, "last_finish_reason", "") or "")
                self._emit("llm_done", f"Turn {turn} responded in {elapsed:.1f}s ({len(tool_calls)} tool call(s))")
                self._append_metadata_line(
                    "turn_trace.jsonl",
                    json.dumps(
                        {
                            "ts": datetime.now(timezone.utc).isoformat(),
                            "turn": turn,
                            "max_turns": self.max_turns,
                            "phase": "critique" if critique_prompt_sent else "drafting",
                            "elapsed_s": round(elapsed, 2),
                            "finish_reason": finish,
                            "tool_calls": [self._summarize_tool_call(tc.name, tc.arguments) for tc in tool_calls],
                            "content_chars": len(content),
                        }
                    ),
                )

                if tool_calls:
                    no_tool_streak = 0
                    messages.append(
                        {
                            "role": "assistant",
                            "content": content,
                            "tool_calls": [
                                {
                                    "id": tc.id,
                                    "type": "function",
                                    "function": {"name": tc.name, "arguments": json.dumps(tc.arguments)},
                                }
                                for tc in tool_calls
                            ],
                        }
                    )
                    for tc in tool_calls:
                        out = self._dispatch_tool(tc.name, tc.arguments)
                        messages.append({"role": "tool", "tool_call_id": tc.id, "content": out})

                    if not self.manuscript.outline and turn >= outline_deadline and not outline_nudged:
                        outline_nudged = True
                        self._emit("nudge", f"Turn {turn}/{self.max_turns}: nudging agent to call set_outline and begin drafting")
                        messages.append(
                            {
                                "role": "user",
                                "content": (
                                    f"BUDGET CHECK: You have used {turn}/{self.max_turns} turns and have NOT called `set_outline` yet. "
                                    "STOP reading more tasks and STOP searching the web. Call `set_outline` NOW and begin drafting sections "
                                    "with `write_section` using the verified evidence already in context."
                                ),
                            }
                        )
                    elif len(self.manuscript.sections) == 0 and turn >= draft_deadline and not draft_nudged:
                        draft_nudged = True
                        self._emit("nudge", f"Turn {turn}/{self.max_turns}: nudging agent to draft sections immediately")
                        messages.append(
                            {
                                "role": "user",
                                "content": (
                                    f"BUDGET CHECK: You have used {turn}/{self.max_turns} turns with 0 sections drafted. "
                                    "You MUST call `set_outline` (if unset) and `write_section` on your very next turn."
                                ),
                            }
                        )

                    if critique_prompt_sent:
                        self._reviewer_turn_count += 1
                        actions_summary = ", ".join(
                            f"{tc.name}({tc.arguments.get('heading') or ''})"
                            if tc.name in ("write_section", "edit_section")
                            else tc.name
                            for tc in tool_calls
                        )
                        note = f"## Reviewer Revision Turn {turn}\nActions: {actions_summary}"
                        if content.strip():
                            note += f"\n\n{content.strip()}"
                        self._reviewer_notes.append(note)
                        self._write_reviewer_metadata()

                    if self.manuscript.finalized:
                        if self.manuscript.pending_sections():
                            self.manuscript.finalized = False
                            self._complete_pending_sections()
                        if not critique_prompt_sent:
                            critique_prompt_sent = True
                            self.manuscript.finalized = False
                            audit = self._audit_manuscript()
                            self._emit("critique", "Triggering mandatory Self-Critique & Citation Verification pass...")
                            independent_report = self._run_independent_reviewer(audit, kg_brief)
                            critique_prompt = PAPER_SELF_CRITIQUE_TEMPLATE.format(audit_json=json.dumps(audit, indent=2))
                            if independent_report:
                                critique_prompt += (
                                    "\n\n=== INDEPENDENT EXTERNAL REFEREE REPORT (FRESH CONTEXT) ===\n"
                                    f"{independent_report}\n\n"
                                    "Address EVERY valid defect above. Prefer `edit_section(heading, old_text, new_text)` "
                                    "for surgical fixes so you do not risk truncating long sections, then run "
                                    "`audit_manuscript` and `finalize_paper`."
                                )
                            header = f"# Mandatory Reviewer #2 Self-Critique\n\n## Audit Input\n```json\n{json.dumps(audit, indent=2)}\n```"
                            if independent_report:
                                header += f"\n\n## Independent External Referee Report (Fresh Context)\n\n{independent_report}"
                            self._reviewer_notes.append(header)
                            self._write_reviewer_metadata()
                            messages.append(
                                {
                                    "role": "user",
                                    "content": critique_prompt,
                                }
                            )
                            continue
                        break
                    continue

                # No tool calls returned on this turn
                if finish == "length":
                    adapt_note = _adapt_for_length()
                    self._emit("retry", f"Turn {turn} hit finish=length with 0 tool calls; adapting ({adapt_note})")
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                "Your previous turn hit the output token limit before emitting a tool call. "
                                "Keep internal reasoning brief and immediately emit a `set_outline` or `write_section` tool call."
                            ),
                        }
                    )
                    continue

                no_tool_streak += 1
                if turn == 1 and not self.manuscript.is_populated():
                    self._emit("fallback", "Model did not emit native tool_calls; switching to staged 4-phase agentic loop...")
                    return self._run_staged_llm_loop()

                if content.strip():
                    messages.append({"role": "assistant", "content": content})
                    if critique_prompt_sent:
                        self._reviewer_turn_count += 1
                        self._reviewer_notes.append(f"## Reviewer Critique Turn {turn} (prose)\n\n{content.strip()}")
                        self._write_reviewer_metadata()

                pending = self.manuscript.pending_sections()
                if pending:
                    if no_tool_streak >= 2:
                        self._complete_pending_sections()
                        break
                    messages.append(
                        {
                            "role": "user",
                            "content": PAPER_PENDING_NUDGE_TEMPLATE.format(
                                count=len(pending),
                                pending=pending,
                                next_heading=pending[0],
                            ),
                        }
                    )
                    continue

                if self.manuscript.is_populated() and not critique_prompt_sent:
                    critique_prompt_sent = True
                    audit = self._audit_manuscript()
                    messages.append(
                        {
                            "role": "user",
                            "content": PAPER_AUDIT_REVIEW_TEMPLATE.format(audit_json=json.dumps(audit, indent=2)),
                        }
                    )
                    continue

                if self.manuscript.is_populated():
                    break
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            log.warning("paper-agent LLM loop encountered error (%s); completing remaining sections", exc)
            self._emit("error", f"LLM error ({type(exc).__name__}: {exc}); completing remaining sections")

        if self.manuscript.is_populated():
            if self.manuscript.pending_sections() or not self.manuscript.has_conclusion():
                self._complete_pending_sections()
            if not self.manuscript.references and self.source_refs:
                self.manuscript.set_references(self.source_refs)
            final_md = self.manuscript.render()
            finished_reason = (
                "error"
                if last_exc is not None
                else (
                    "finalized"
                    if self.manuscript.finalized
                    else ("max_turns_reached" if self.turns_used >= self.max_turns else "stopped")
                )
            )
            self._write_references_audit()
            self._write_run_summary(
                started_at=started_at,
                duration_s=time.time() - run_t0,
                verified_tasks=len(tasks),
                finished_reason=finished_reason,
                final_chars=len(final_md),
            )
            self._emit("done", f"Paper generation complete ({len(final_md)} chars)", push_manuscript=True)
            return final_md

        if self.require_llm:
            if last_exc is not None:
                raise last_exc
            self._emit("fallback", "Tool loop ended without a populated manuscript; falling back to staged 4-phase LLM loop...")
            return self._run_staged_llm_loop()

        return self._run_deterministic_loop()

    def _run_deterministic_loop(self) -> str:
        """Execute the 4-stage outline -> section drafting -> audit -> finalize pipeline deterministically."""
        return generate_paper_deterministic(self.report_text, question=self.question)


def generate_paper_deterministic(report_text: str, question: str = "") -> str:
    """Deterministically compile a domain-agnostic research paper from verified report markdown."""
    title = "Research Synthesis"
    if question:
        q_clean = question.strip().rstrip("?.")
        if len(q_clean) > 5:
            title = f"Investigation into {q_clean}: A Formal Research Synthesis"

    intro, parsed_sections = _parse_report_sections(report_text)
    if intro:
        abstract = intro
    elif question:
        abstract = f"This paper synthesizes the verified findings and experimental results produced for the research question: {question.strip()}"
    else:
        abstract = "This paper synthesizes the verified findings and experimental results of the research run."

    code_blocks: list[str] = []
    tables: list[str] = []
    substantive_sections: dict[str, str] = {}
    for sec in parsed_sections:
        if sec["is_audit"]:
            continue
        content = sec["content"]
        for m in re.finditer(r"```python[\s\S]*?```", content):
            if m.group(0) not in code_blocks:
                code_blocks.append(m.group(0))
        for m in re.finditer(r"(\|.+?\|\n\|[-:\s|]+\|\n(?:\|.+?\|\n?)+)", content):
            tb = m.group(0).strip()
            if tb.count("\n") >= 2 and tb not in tables:
                tables.append(tb)
        substantive_sections[sec["title"]] = content

    manuscript = PaperManuscript(title=title, abstract=abstract)
    intro_lead = (
        f"This study investigates the following research question: **{question.strip()}**"
        if question and question.strip()
        else "This study synthesizes the verified findings produced by the Erebor Automated Research Platform."
    )
    intro_body = intro or "The sections below compile the verified analytical, algorithmic, and experimental findings from the run."
    manuscript.sections["1. Introduction"] = f"{intro_lead}\n\n{intro_body}"
    manuscript.outline.append("1. Introduction")

    sec_num = 2
    if substantive_sections:
        heading = f"{sec_num}. Verified Findings and Analysis"
        manuscript.sections[heading] = "\n\n".join(
            f"### {sec_name}\n\n{sec_body}" for sec_name, sec_body in substantive_sections.items()
        )
        manuscript.outline.append(heading)
        sec_num += 1

    if code_blocks:
        heading = f"{sec_num}. Experimental Implementations"
        lead = "The following self-contained Python implementations were executed and verified during the run:"
        manuscript.sections[heading] = lead + "\n\n" + "\n\n".join(code_blocks[:3])
        manuscript.outline.append(heading)
        sec_num += 1

    if tables:
        heading = f"{sec_num}. Evidence and Comparison Matrix"
        manuscript.sections[heading] = tables[0]
        manuscript.outline.append(heading)

    manuscript.sections["Conclusion"] = (
        intro or "The verified tasks above summarize the current findings, methods, and open boundaries for this investigation."
    )
    manuscript.outline.append("Conclusion")
    manuscript.references = _extract_references(report_text)
    return manuscript.render()


def generate_research_paper(
    report_text: str,
    question: str = "",
    llm: LLMClient | None = None,
    store: TaskStore | None = None,
    vectors: VectorStore | None = None,
    artefacts_path: str = "artefacts",
    max_turns: int = 30,
    kg_hops: int = 2,
    thread_num: int = 4,
    temperature: float | None = None,
    outline_passes: int = 2,
    max_output_tokens: int = 16384,
    on_progress: ProgressCallback | None = None,
    require_llm: bool = False,
    stats_out: dict[str, Any] | None = None,
) -> str:
    """Run the multi-turn PaperAgentLoop to author, verify, and finalize an academic research paper."""
    loop = PaperAgentLoop(
        report_text=report_text,
        question=question,
        llm=llm,
        store=store,
        vectors=vectors,
        artefacts_path=artefacts_path,
        max_turns=max_turns,
        kg_hops=kg_hops,
        thread_num=thread_num,
        temperature=temperature,
        outline_passes=outline_passes,
        max_output_tokens=max_output_tokens,
        on_progress=on_progress,
        require_llm=require_llm,
    )
    out = loop.run()
    if stats_out is not None:
        stats_out["turns_used"] = loop.turns_used
        stats_out["max_turns"] = loop.max_turns
    return out


def write_paper_markdown(artefacts_path: str, paper_text: str) -> Path | None:
    """Persist `paper_text` to `<artefacts_path>/paper.md` (best-effort; never raises)."""
    if not (paper_text or "").strip():
        return None
    try:
        dest = Path(artefacts_path) / "paper.md"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(paper_text, encoding="utf-8")
        return dest
    except OSError as exc:
        log.warning("failed to write paper.md under %s: %s", artefacts_path, exc)
        return None
