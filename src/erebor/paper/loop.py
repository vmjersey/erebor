"""Multi-turn agentic paper-authoring loop and public generation entrypoints."""
from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

from ..logging import console, get_logger
from ..prompts.paper import (
    PAPER_AGENT_SYSTEM_PROMPT,
    PAPER_AUDIT_REVIEW_TEMPLATE,
    PAPER_EXPAND_OUTLINE_SYSTEM,
    PAPER_EXPAND_OUTLINE_USER_TEMPLATE,
    PAPER_INITIAL_USER_TEMPLATE,
    PAPER_OUTLINE_SYSTEM,
    PAPER_OUTLINE_USER_TEMPLATE,
    PAPER_PENDING_NUDGE_TEMPLATE,
    PAPER_SECTION_DRAFT_TEMPLATE,
    PAPER_SELF_CRITIQUE_TEMPLATE,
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
        self.on_progress = on_progress
        self.require_llm = require_llm
        self.manuscript = PaperManuscript()

        self.intro, self.report_sections = _parse_report_sections(report_text)
        self.source_refs = _extract_references(report_text)
        self.external_search_corpus: list[str] = []
        self._tool_ctx = ToolContext(workdir=artefacts_path)
        self._dispatcher = PaperToolDispatcher(self)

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
            issues.append("Missing abstract (call `set_outline`).")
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

        if not self.manuscript.references:
            warnings.append("Bibliography is empty. Call `set_references` with verified sources.")

        self.manuscript.audited = True
        status = "PASS" if not issues else "NEEDS_REVISION"
        return {
            "status": status,
            "issues": issues,
            "warnings": warnings,
            "sections_drafted": len(self.manuscript.sections),
            "outline_total": len(self.manuscript.outline),
            "reference_count": len(self.manuscript.references),
            "total_chars": len(rendered),
        }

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
                {"role": "system", "content": PAPER_OUTLINE_SYSTEM},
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
                sec_json=sec_json[:4000],
            )
            sec_body = self.llm.chat(
                [
                    {"role": "system", "content": PAPER_AGENT_SYSTEM_PROMPT},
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
                            {"role": "system", "content": PAPER_EXPAND_OUTLINE_SYSTEM},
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
                            {"role": "system", "content": PAPER_AGENT_SYSTEM_PROMPT},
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

        tasks = self._verified_tasks_list()
        self._emit("init", f"Indexed {len(tasks)} verified tasks/sections and {len(self.source_refs)} references")

        toc = "\n".join(f"- [#{t['id']}] {t['title']}: {t['preview'][:140]}..." for t in tasks[:25])
        refs_preview = "\n".join(f"- {r}" for r in self.source_refs[:15])

        initial_user_prompt = PAPER_INITIAL_USER_TEMPLATE.format(
            question=self.question or "See report summary",
            summary=self.intro or self.report_text[:1500],
            count=len(tasks),
            toc=toc,
            refs_preview=refs_preview or "(inspect tasks for citations)",
        )

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": PAPER_AGENT_SYSTEM_PROMPT},
            {"role": "user", "content": initial_user_prompt},
        ]

        critique_prompt_sent = False
        no_tool_streak = 0
        last_exc: Exception | None = None

        try:
            for turn in range(1, self.max_turns + 1):
                t0 = time.time()
                self._emit("llm_turn", f"Turn {turn}/{self.max_turns}: calling LLM...")
                tool_calls = []
                content = ""
                if hasattr(self.llm, "chat_tools"):
                    try:
                        cr = self.llm.chat_tools(messages, PAPER_TOOLS)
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
                self._emit("llm_done", f"Turn {turn} responded in {elapsed:.1f}s ({len(tool_calls)} tool call(s))")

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

                    if self.manuscript.finalized:
                        if self.manuscript.pending_sections():
                            self.manuscript.finalized = False
                            self._complete_pending_sections()
                        if not critique_prompt_sent:
                            critique_prompt_sent = True
                            self.manuscript.finalized = False
                            audit = self._audit_manuscript()
                            self._emit("critique", "Triggering mandatory Self-Critique & Citation Verification pass...")
                            messages.append(
                                {
                                    "role": "user",
                                    "content": PAPER_SELF_CRITIQUE_TEMPLATE.format(audit_json=json.dumps(audit, indent=2)),
                                }
                            )
                            continue
                        break
                    continue

                # No tool calls returned on this turn
                no_tool_streak += 1
                if turn == 1 and not self.manuscript.is_populated():
                    self._emit("fallback", "Model did not emit native tool_calls; switching to staged 4-phase agentic loop...")
                    return self._run_staged_llm_loop()

                if content.strip():
                    messages.append({"role": "assistant", "content": content})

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
            self._emit("done", f"Paper generation complete ({len(final_md)} chars)", push_manuscript=True)
            return final_md

        if self.require_llm:
            if last_exc is not None:
                raise last_exc
            raise RuntimeError("LLM paper generation failed without producing a manuscript.")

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
    on_progress: ProgressCallback | None = None,
    require_llm: bool = False,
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
        on_progress=on_progress,
        require_llm=require_llm,
    )
    return loop.run()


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
