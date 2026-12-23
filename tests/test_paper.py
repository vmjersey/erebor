from __future__ import annotations

import json
import pytest

from erebor.llm import ChatResult, ChatToolCall as ToolCall
from erebor.paper import (
    PaperAgentLoop,
    _clean_scaffolding,
    _detect_scaffolding_leaks,
    _extract_references,
    generate_paper_deterministic,
    generate_research_paper,
)
from erebor.store.db import TaskStore


SAMPLE_REPORT = """# Research Report

Question: Does a rational Hodge class algebraic on one member remain algebraic across a family?

The overall conclusion is negative: as a general persistence statement, a Hodge class that is algebraic on one member of a continuous family need not remain algebraic throughout the family.

## Hodge conjecture baseline

Report the exact statement of the Hodge conjecture.
Success criterion: statement naming the coefficient field and polarization.
[orchestrator note: Previous attempt was rejected: fix citation.]

### Statement of the Hodge Conjecture
Let $X$ be a smooth complex projective variety. For each integer $p$, the conjecture asserts that every cohomology class of type $(p,p)$ with rational coefficients is algebraic.

### References
1. Deligne, Pierre. "The Hodge Conjecture." In The Millennium Prize Problems, AMS, 2006.
2. Voisin, Claire. Hodge Theory and Complex Algebraic Geometry. Cambridge University Press, 2002.

## Hodge numbers computation

```python
def check_hodge():
    b2 = 22
    pg = 1
    h11 = b2 - 2 * pg
    assert h11 == 20
    print("All assertions passed!")
```

## Summary Table

| Hypothesis | Source | Implication |
|---|---|---|
| Smooth proper | SGA 7 | Algebraicity specializes over DVR |
| Polarized VHS | CDK 1995 | Hodge locus is countable union of algebraic sets |
"""


class FakeToolLLM:
    """Scripted multi-turn tool-calling LLM to test the PaperAgentLoop end-to-end."""

    def __init__(self, scripted_turns: list[ChatResult]) -> None:
        self.turns = list(scripted_turns)
        self.calls: list[list[dict]] = []

    def chat_tools(self, messages: list[dict], tools: list[dict], temperature: float = 0.2) -> ChatResult:
        self.calls.append(list(messages))
        if self.turns:
            return self.turns.pop(0)
        return ChatResult(content="Done", tool_calls=[])


def test_clean_scaffolding_removes_prompts_and_notes():
    cleaned = _clean_scaffolding(SAMPLE_REPORT)
    assert "[orchestrator note:" not in cleaned
    assert "Success criterion:" not in cleaned
    assert "Report the exact statement" not in cleaned
    assert "Statement of the Hodge Conjecture" in cleaned


def test_extract_references():
    refs = _extract_references(SAMPLE_REPORT)
    assert len(refs) >= 2
    assert any("Deligne" in r for r in refs)
    assert any("Voisin" in r for r in refs)


def test_generate_paper_deterministic_structure():
    paper = generate_paper_deterministic(SAMPLE_REPORT, question="Does a Hodge class remain algebraic?")
    assert "# Investigation into Does a Hodge class remain algebraic" in paper
    assert "## Abstract" in paper
    assert "## 1. Introduction" in paper
    assert "## 2. Verified Findings and Analysis" in paper
    assert "```python" in paper
    assert "check_hodge()" in paper
    assert "## References" in paper
    assert "[orchestrator note:" not in paper
    assert "Success criterion:" not in paper

    # Domain-agnostic check: an unrelated topic must never leak Hodge Conjecture text
    ml_report = "# Research Report\n\nQuestion: Streaming triangle counting.\n\nWe propose a reservoir estimator.\n\n## Reservoir Estimator\n\nVariance bound proved.\n"
    ml_paper = generate_paper_deterministic(ml_report, question="Streaming triangle counting")
    assert "Hodge" not in ml_paper
    assert "Deligne" not in ml_paper
    assert "Reservoir Estimator" in ml_paper


def test_generate_research_paper_empty_and_fallback():
    empty = generate_research_paper("")
    assert "No report content provided" in empty

    res = generate_research_paper(SAMPLE_REPORT)
    assert "## Abstract" in res
    assert "## Conclusion" in res


def test_paper_agent_loop_outline_draft_critique_revise(tmp_path):
    """Test the full synchronous multi-turn agentic loop:
    explore -> outline -> draft sections -> audit (catches fabricated citation & missing section)
    -> revise -> self-critique turn -> finalize."""
    store = TaskStore(tmp_path / "t.db")
    art_dir = tmp_path / "art"
    t1 = store.add_task("Hodge Loci Structure", "desc", None, 10, "verified", "orch")
    store.set_result(
        t1.id,
        "By Cattani, Deligne, and Kaplan (1995), the Hodge locus is a countable union of closed algebraic subvarieties.",
    )
    store.save_artefact(t1.id, "calc.py", "assert 29 + 4 == 33\n", "code", base_dir=str(art_dir))

    scripted = [
        # Turn 1: Agent explores verified tasks and searches context
        ChatResult(
            content="Inspecting tasks and searching context.",
            tool_calls=[
                ToolCall(id="tc1", name="list_verified_tasks", arguments={}),
                ToolCall(id="tc2", name="search_context", arguments={"query": "Cattani Deligne Kaplan", "k": 3}),
                ToolCall(id="tc3", name="read_task_result", arguments={"task_id": t1.id}),
                ToolCall(id="tc4", name="read_artefact", arguments={"task_id": t1.id, "name": "calc.py"}),
            ],
        ),
        # Turn 2: Agent sets the outline and drafts the first section, plus sets a fabricated reference
        ChatResult(
            content="Setting outline and drafting Section 1.",
            tool_calls=[
                ToolCall(
                    id="tc5",
                    name="set_outline",
                    arguments={
                        "title": "Hodge Loci and Deformation Invariance in Algebraic Families",
                        "abstract": "We show that rational Hodge classes do not remain algebraic across general families.",
                        "sections": ["Introduction", "Structure of Hodge Loci", "Conclusion"],
                    },
                ),
                ToolCall(
                    id="tc6",
                    name="write_section",
                    arguments={
                        "heading": "Introduction",
                        "content": "We examine whether algebraicity persists in smooth projective families.",
                    },
                ),
                ToolCall(
                    id="tc7",
                    name="set_references",
                    arguments={
                        "references": [
                            "Cattani, E., Deligne, P., & Kaplan, A. (1995). On the locus of Hodge classes. JAMS.",
                            "Zorblax, Q. (2099). Quantum Hyper-Hodge Hallucinations.",
                        ]
                    },
                ),
                # Agent prematurely tries to finalize while 2 sections are still missing and 1 citation is fabricated
                ToolCall(id="tc8", name="finalize_paper", arguments={}),
            ],
        ),
        # Turn 3: Audit rejected finalize_paper! Agent drafts missing sections, removes fabricated ref, and calls finalize_paper
        ChatResult(
            content="Fixing missing sections and removing unverified citation.",
            tool_calls=[
                ToolCall(
                    id="tc9",
                    name="write_section",
                    arguments={
                        "heading": "Structure of Hodge Loci",
                        "content": "By Cattani, Deligne, and Kaplan (1995), the locus is a countable union of algebraic subvarieties.\n\n```python\nassert 29 + 4 == 33\n```",
                    },
                ),
                ToolCall(
                    id="tc10",
                    name="write_section",
                    arguments={
                        "heading": "Conclusion",
                        "content": "Deformation invariance fails in general outside special subvarieties.",
                    },
                ),
                ToolCall(
                    id="tc11",
                    name="set_references",
                    arguments={
                        "references": [
                            "Cattani, E., Deligne, P., & Kaplan, A. (1995). On the locus of Hodge classes. JAMS.",
                            "Deligne, Pierre. (2006). The Hodge Conjecture. AMS.",
                        ]
                    },
                ),
                ToolCall(id="tc12", name="audit_manuscript", arguments={}),
                ToolCall(id="tc13", name="finalize_paper", arguments={}),
            ],
        ),
        # Turn 4: Self-critique turn triggered after first valid finalize_paper; agent reads manuscript and confirms finalization
        ChatResult(
            content="Performing final self-critique verification and finalizing.",
            tool_calls=[
                ToolCall(id="tc14", name="read_manuscript", arguments={}),
                ToolCall(id="tc15", name="finalize_paper", arguments={"summary_note": "Verified all citations and sections."}),
            ],
        ),
    ]

    fake_llm = FakeToolLLM(scripted)
    paper = generate_research_paper(
        SAMPLE_REPORT,
        question="Does algebraicity persist across families?",
        llm=fake_llm,  # type: ignore[arg-type]
        store=store,
        artefacts_path=str(art_dir),
    )

    assert "# Hodge Loci and Deformation Invariance in Algebraic Families" in paper
    assert "## Abstract" in paper
    assert "## 1. Introduction" in paper
    assert "## 2. Structure of Hodge Loci" in paper
    assert "assert 29 + 4 == 33" in paper
    assert "## Conclusion" in paper
    assert "Cattani, E., Deligne, P., & Kaplan, A. (1995)" in paper
    # The fabricated citation was caught by audit_manuscript and removed during revision!
    assert "Zorblax" not in paper
    # Confirm all 4 scripted turns were executed
    assert len(fake_llm.calls) == 4


def test_paper_agent_tools_search_and_audit(monkeypatch, tmp_path):
    """Verify arxiv_search and web_search tool integration and audit citation validation."""
    monkeypatch.setattr(
        "erebor.paper.run_arxiv_search",
        lambda ctx, args: "arXiv:2107.08838 — Baldi, Klingler, Ullmo (2021): On the distribution of the Hodge locus.",
    )
    monkeypatch.setattr(
        "erebor.paper.run_web_search",
        lambda ctx, args: "Movasati (2022) — On a Hodge locus and variational Hodge conjecture.",
    )

    loop = PaperAgentLoop(SAMPLE_REPORT, question="Variational Hodge?", artefacts_path=str(tmp_path))

    # Run arxiv_search and web_search via dispatcher
    arx_out = loop._dispatch_tool("arxiv_search", {"query": "Baldi Klingler Ullmo"})
    assert "Baldi, Klingler, Ullmo" in arx_out
    web_out = loop._dispatch_tool("web_search", {"query": "Movasati Hodge locus"})
    assert "Movasati" in web_out

    # Read report section tool
    sec_out = json.loads(loop._dispatch_tool("read_report_section", {"query": "Hodge numbers"}))
    assert len(sec_out["matches"]) >= 1

    # Now set outline, write section, and cite Baldi/Movasati (which came from arxiv/web search)
    loop._dispatch_tool(
        "set_outline",
        {
            "title": "Test Title",
            "abstract": "Test Abstract",
            "sections": ["Main Findings"],
        },
    )
    loop._dispatch_tool(
        "write_section",
        {
            "heading": "Main Findings",
            "content": "Baldi, Klingler, and Ullmo (2021) and Movasati (2022) analyze the Hodge locus.",
        },
    )
    loop._dispatch_tool(
        "set_references",
        {
            "references": [
                "Baldi, G., Klingler, B., & Ullmo, E. (2021). On the distribution of the Hodge locus. arXiv:2107.08838.",
                "Movasati, H. (2022). On a Hodge locus.",
            ]
        },
    )

    audit = json.loads(loop._dispatch_tool("audit_manuscript", {}))
    assert audit["status"] == "PASS"
    assert audit["issues"] == []


def test_paper_agent_loop_auto_completes_missing_sections_and_conclusion():
    """If the LLM stops calling tools after writing only §1 and §2 (and includes duplicate
    section headings inside content), the loop strips duplicate headings and automatically
    completes all remaining outline sections including Conclusion."""
    report_with_subbullets = SAMPLE_REPORT + """
### Sources
* **Claire Voisin**, *Hodge Theory and Complex Algebraic Geometry* (CUP, 2003).
    * *Result:* Voisin discusses the deformation of algebraic cycles.
"""
    scripted = [
        ChatResult(
            content="Setting outline and writing first two sections.",
            tool_calls=[
                ToolCall(
                    id="t1",
                    name="set_outline",
                    arguments={
                        "title": "Persistent Algebraicity in Families",
                        "abstract": "We resolve the persistence question.",
                        "sections": [
                            "1. Introduction",
                            "2. Preliminaries",
                            "3. Hodge Loci and Noether-Lefschetz",
                            "4. Conclusion",
                        ],
                    },
                ),
                ToolCall(
                    id="t2",
                    name="write_section",
                    arguments={
                        "heading": "1. Introduction",
                        "content": "## 1. Introduction\n\n### 1.1 The question\nWe study families of projective varieties.",
                    },
                ),
                ToolCall(
                    id="t3",
                    name="write_section",
                    arguments={
                        "heading": "2. Preliminaries",
                        "content": "## 2. Preliminaries\n\nLet X be a smooth projective variety.",
                    },
                ),
            ],
        ),
        # Turn 2 & 3: Model stops emitting tool calls while sections 3 and 4 (Conclusion) are still pending
        ChatResult(content="I have finished the first two sections.", tool_calls=[]),
        ChatResult(content="Proceeding.", tool_calls=[]),
    ]

    class FakePartialLLM(FakeToolLLM):
        def chat(self, messages: list[dict], tools=None, temperature: float = 0.2) -> str:
            user_msg = messages[-1]["content"]
            if "Conclusion" in user_msg:
                return "In conclusion, rational Hodge classes do not remain algebraic across general families."
            return "By Cattani-Deligne-Kaplan, the Hodge locus is a countable union of closed algebraic subvarieties."

    llm = FakePartialLLM(scripted)
    paper = generate_research_paper(report_with_subbullets, question="Does algebraicity persist?", llm=llm)  # type: ignore[arg-type]

    # 1. Duplicate "## 1. Introduction" inside content was stripped
    assert paper.count("## 1. Introduction") == 1
    assert paper.count("## 2. Preliminaries") == 1
    # 2. Missing sections 3 and 4 (Conclusion) were automatically drafted
    assert "## 3. Hodge Loci and Noether-Lefschetz" in paper
    assert "## 4. Conclusion" in paper
    assert "In conclusion, rational Hodge classes do not remain algebraic" in paper
    # 3. References preserve **Claire Voisin** and exclude "Result:*" commentary sub-bullets
    assert "**Claire Voisin**" in paper
    assert "Result:*" not in paper


def test_paper_agent_query_graph_tool(tmp_path):
    store = TaskStore(tmp_path / "p.db")
    t = store.add_task("Main Bound", "d", "planner", 10, "verified", "o")
    store.ingest_kg_payload(
        t.id,
        {
            "nodes": [
                {"name": "w_i", "kind": "Symbol", "summary": "Normalized calibration weight in [0,1]"},
                {"name": "Theorem 2", "kind": "Theorem", "summary": "P >= 1 - alpha - gap"},
            ],
            "edges": [
                {"src": "Theorem 2", "src_kind": "Theorem", "relation": "USES_SYMBOL", "dst": "w_i", "dst_kind": "Symbol"}
            ],
        },
    )
    loop = PaperAgentLoop(SAMPLE_REPORT, question="Q?", store=store, artefacts_path=str(tmp_path))
    out = json.loads(loop._dispatch_tool("query_graph", {"query": "Theorem 2", "kind": "Theorem"}))
    assert out["count"] == 1
    assert out["nodes"][0]["name"] == "Theorem 2"
    assert out["nodes"][0]["outgoing"][0]["target"] == "w_i"


def test_audit_manuscript_strict_arxiv_doi_check(tmp_path):
    loop = PaperAgentLoop(
        "# Research Report\n\n## Finding\n\nVerified arXiv:2202.13415 and DOI 10.1234/abc.567.\n",
        question="Test?",
        artefacts_path=str(tmp_path),
    )
    loop._dispatch_tool("set_outline", {"title": "T", "abstract": "A", "sections": ["Conclusion"]})
    loop._dispatch_tool("write_section", {"heading": "Conclusion", "content": "Done."})
    loop._dispatch_tool(
        "set_references",
        {
            "references": [
                "Barber et al. (2023). Conformal prediction. arXiv:2202.13415.",
                "Smith et al. (2024). Real DOI paper. doi:10.1234/abc.567.",
                "Fake Author (2025). Hallucinated paper. arXiv:9999.99999.",
            ]
        },
    )
    audit = json.loads(loop._dispatch_tool("audit_manuscript", {}))
    assert audit["status"] == "NEEDS_REVISION"
    assert any("9999.99999" in iss for iss in audit["issues"])
    assert not any("2202.13415" in iss for iss in audit["issues"])
    assert not any("10.1234/abc.567" in iss for iss in audit["issues"])


def test_parse_report_sections_slices_by_line_not_char():
    from erebor.paper import _parse_report_sections

    report = (
        "# Research Report\n\n"
        "Question: How fast does it converge?\n\n"
        "Summary paragraph line.\n\n"
        "## First Section\n\n"
        "Body of first section.\n\n"
        "## Second Section\n\n"
        "Body of second section.\n"
    )
    intro, sections = _parse_report_sections(report)
    assert intro == "Summary paragraph line."
    assert [s["title"] for s in sections] == ["First Section", "Second Section"]
    assert sections[0]["content"] == "Body of first section."
    assert sections[1]["content"] == "Body of second section."


def test_paper_agent_dedup_search_cap_and_kg_citation_seeding(tmp_path, monkeypatch):
    import erebor.paper as paper_pkg
    from erebor.paper.loop import PaperAgentLoop
    from erebor.store.db import TaskStore

    store = TaskStore(tmp_path / "p.db")
    t1 = store.add_task("T1", "desc", "research", 10, "verified", "o")
    store.set_result(t1.id, "Verified result body " * 50)
    store.upsert_kg_node("arXiv:2202.13415", "Citation", "Barber et al. (2023) NexCP", source_task_id=t1.id)

    web_calls = 0

    def _fake_web(_ctx, args):
        nonlocal web_calls
        web_calls += 1
        return f"web result for {args.get('query')}"

    monkeypatch.setattr(paper_pkg, "run_web_search", _fake_web)

    loop = PaperAgentLoop(report_text="# Report\n\nIntro.", question="Q?", store=store)
    # KG citation was seeded into source_refs at init
    assert any("2202.13415" in r for r in loop.source_refs)

    # Duplicate read_task_result is blocked
    first_read = loop._dispatch_tool("read_task_result", {"task_id": t1.id})
    assert "Verified result body" in first_read
    second_read = loop._dispatch_tool("read_task_result", {"task_id": t1.id})
    assert "ALREADY READ" in second_read

    # Duplicate web_search is blocked
    r1 = loop._dispatch_tool("web_search", {"query": "Asai Fukunaga  tie-breaking"})
    assert "web result" in r1
    r2 = loop._dispatch_tool("web_search", {"query": "  asai   fukunaga tie-breaking "})
    assert "ALREADY SEARCHED" in r2
    assert web_calls == 1

    # External search budget cap kicks in after MAX_EXTERNAL_SEARCHES unique calls
    for i in range(2, loop._dispatcher.MAX_EXTERNAL_SEARCHES + 2):
        out = loop._dispatch_tool("web_search", {"query": f"unique query {i}"})
        if i <= loop._dispatcher.MAX_EXTERNAL_SEARCHES:
            assert "web result" in out
        else:
            assert "EXTERNAL SEARCH BUDGET REACHED" in out
    assert web_calls == loop._dispatcher.MAX_EXTERNAL_SEARCHES


def test_paper_agent_pacing_nudge_and_finish_length_recovery():
    from erebor.llm import ChatResult, ChatToolCall
    from erebor.paper.loop import PaperAgentLoop

    seen_overrides: list[tuple[int | None, str | None]] = []
    seen_nudges: list[str] = []

    class PacedFakeLLM:
        def __init__(self) -> None:
            self.turns = 0
            self.last_finish_reason = "stop"
            self.config = type("_C", (), {"max_output_tokens": 8192, "reasoning_effort": "high"})()

        def chat_tools(self, messages, tools, *, max_tokens=None, reasoning_effort=None):
            self.turns += 1
            seen_overrides.append((max_tokens, reasoning_effort))
            last_user = messages[-1]["content"] if messages and messages[-1].get("role") == "user" else ""
            if "BUDGET CHECK:" in last_user:
                seen_nudges.append(last_user)
            if self.turns <= 4:
                self.last_finish_reason = "tool_calls"
                return ChatResult(content="", tool_calls=[ChatToolCall(id=f"c{self.turns}", name="list_verified_tasks", arguments={})])
            if self.turns == 5:
                # Simulate Turn 29 finish=length truncation inside reasoning
                self.last_finish_reason = "length"
                return ChatResult(content="", tool_calls=[])
            if self.turns == 6:
                self.last_finish_reason = "tool_calls"
                return ChatResult(
                    content="",
                    tool_calls=[
                        ChatToolCall(
                            id="o1",
                            name="set_outline",
                            arguments={"title": "Recovered Paper", "abstract": "Concise abstract.", "sections": ["Introduction", "Conclusion"]},
                        ),
                        ChatToolCall(id="s1", name="write_section", arguments={"heading": "Introduction", "content": "Intro text."}),
                        ChatToolCall(id="s2", name="write_section", arguments={"heading": "Conclusion", "content": "Conclusion text."}),
                    ],
                )
            self.last_finish_reason = "tool_calls"
            return ChatResult(content="", tool_calls=[ChatToolCall(id="f1", name="finalize_paper", arguments={})])

    loop = PaperAgentLoop(
        report_text="# Report\n\n## Finding\n\nSome finding.",
        question="Test Q?",
        llm=PacedFakeLLM(),
        max_turns=12,
    )
    out = loop.run()
    assert "# Recovered Paper" in out
    assert "Intro text." in out
    assert len(seen_nudges) >= 1  # outline pacing nudge fired at turn 4 (max_turns // 3)
    # After turn 5 hit finish=length, turn 6 received adapted max_tokens=16384 and reasoning_effort='medium'
    assert seen_overrides[5] == (16384, "medium")


def test_paper_agent_stage0_reviews_every_verified_task_across_batches(tmp_path):
    import json
    from erebor.llm import ChatResult, ChatToolCall
    from erebor.paper.loop import PaperAgentLoop
    from erebor.store.db import TaskStore

    store = TaskStore(tmp_path / "full_corpus.db")
    created_ids: list[int] = []
    for i in range(1, 13):
        t = store.add_task(f"Verified Task {i}", f"Goal {i}", "research", 10, "verified", "o")
        store.set_result(t.id, f"Unique finding F{i}: " + ("detail " * 400))  # ~2800 chars each -> ~33k chars total
        created_ids.append(t.id)

    batch_calls: list[str] = []
    seen_initial_prompt: list[str] = []

    class FullReviewLLM:
        def __init__(self) -> None:
            self.last_finish_reason = "stop"
            # Small max_input_tokens so 12 tasks MUST split across multiple batches
            self.config = type("_C", (), {"max_input_tokens": 7000, "max_output_tokens": 4096, "reasoning_effort": ""})()

        def chat(self, messages, **_kw):
            text = messages[-1]["content"]
            batch_calls.append(text)
            return f"Digest covering: {text[:120]}"

        def chat_tools(self, messages, tools, **_kw):
            if not seen_initial_prompt:
                seen_initial_prompt.append(messages[-1]["content"])
                return ChatResult(
                    content="",
                    tool_calls=[
                        ChatToolCall(
                            id="o1",
                            name="set_outline",
                            arguments={"title": "Complete Coverage Paper", "abstract": "Covers all 12 tasks.", "sections": ["Intro", "Conclusion"]},
                        ),
                        ChatToolCall(id="s1", name="write_section", arguments={"heading": "Intro", "content": "All findings covered."}),
                        ChatToolCall(id="s2", name="write_section", arguments={"heading": "Conclusion", "content": "Complete synthesis."}),
                    ],
                )
            return ChatResult(content="", tool_calls=[ChatToolCall(id="f1", name="finalize_paper", arguments={})])

    loop = PaperAgentLoop(
        report_text="# Report\n\nSummary.",
        question="Full coverage Q?",
        llm=FullReviewLLM(),
        store=store,
        max_turns=10,
    )
    out = loop.run()
    assert "# Complete Coverage Paper" in out
    # Every single one of the 12 verified tasks was reviewed in Stage 0 across multiple batches
    assert loop.reviewed_task_ids == set(created_ids)
    assert len(batch_calls) >= 2
    assert f"all 12/12 tasks reviewed" in seen_initial_prompt[0]

    # Batch read_task_results tool reads multiple tasks in one call
    batch_res = json.loads(loop._dispatch_tool("read_task_results", {"task_ids": created_ids[:3]}))
    assert batch_res["count"] == 3
    assert [t["id"] for t in batch_res["tasks"]] == created_ids[:3]


def test_audit_manuscript_flags_ref_placeholders_and_missing_display_math():
    loop = PaperAgentLoop(report_text=SAMPLE_REPORT, question="Hodge question")
    loop.manuscript.title = "Test Paper"
    loop.manuscript.abstract = "A concise abstract."
    loop.manuscript.outline = ["Introduction", "Conclusion"]
    loop.manuscript.sections = {
        "Introduction": "We study $X$ and $(p,p)$ classes.",
        "Conclusion": "The result holds for all $p$.",
    }
    loop.manuscript.references = [
        'Deligne, Pierre. "The Hodge Conjecture." 2006. As recorded in the verified corpus; full venue metadata not available in the run artefacts.',
    ]

    audit = loop._audit_manuscript()
    assert audit["status"] == "NEEDS_REVISION"
    assert any("meta/placeholder text" in i for i in audit["issues"])
    assert any("display equations" in w for w in audit["warnings"])

    # Clean bibliography + display math clears both
    loop.manuscript.sections["Introduction"] += "\n\nFollowing Deligne (2006):\n\n$$H^{p,p}(X) \\cap H^{2p}(X, \\mathbb{Q})$$\n"
    loop.manuscript.references = [
        'Deligne, Pierre. "The Hodge Conjecture." In The Millennium Prize Problems, AMS, 2006.',
    ]
    audit2 = loop._audit_manuscript()
    assert audit2["status"] == "PASS"
    assert not audit2["issues"]
    assert not audit2["warnings"]


def test_paper_kg_structural_brief_and_relational_query_graph(tmp_path):
    store = TaskStore(tmp_path / "kg_paper.db")
    t1 = store.add_task("Prove bound", "desc", "research", 10, "verified", "o")
    store.set_result(t1.id, "Proved W <= N/2.")
    t2 = store.add_task("Refute wall trap", "desc", "research", 9, "verified", "o")
    store.set_result(t2.id, "Wall trap oracle count is below minimum.")

    store.ingest_kg_payload(
        t1.id,
        {
            "nodes": [
                {"name": "W(N)", "kind": "Symbol", "summary": "Oracle-normalized waste ratio"},
                {"name": "UpperBoundThm", "kind": "Theorem", "summary": "W(N) <= N^2/(2N-1)"},
                {"name": "WallTrapClaim", "kind": "Theorem", "summary": "Claimed 30% domination"},
                {"name": "FiveKeyBench", "kind": "Experiment", "summary": "Empty grid benchmark"},
                {"name": "MonotoneDecoy", "kind": "Algorithm", "summary": "Deterministic decoy grid"},
            ],
            "edges": [
                {"src": "UpperBoundThm", "src_kind": "Theorem", "relation": "USES_SYMBOL", "dst": "W(N)", "dst_kind": "Symbol"},
                {"src": "UpperBoundThm", "src_kind": "Theorem", "relation": "PROVES", "dst": "W(N)", "dst_kind": "Symbol", "detail": "tight bound"},
                {"src": "UpperBoundThm", "src_kind": "Theorem", "relation": "CONTRADICTS", "dst": "WallTrapClaim", "dst_kind": "Theorem", "detail": "impossible at N=128"},
                {"src": "FiveKeyBench", "src_kind": "Experiment", "relation": "BENCHMARKS", "dst": "MonotoneDecoy", "dst_kind": "Algorithm"},
            ],
        },
    )

    seen_prompts: list[str] = []

    class CaptureLLM:
        def chat_tools(self, messages, tools, **_kw):
            if not seen_prompts:
                seen_prompts.append(messages[-1]["content"])
                return ChatResult(
                    content="",
                    tool_calls=[
                        ToolCall(
                            id="o1",
                            name="set_outline",
                            arguments={"title": "KG Paper", "abstract": "Abstract.", "sections": ["Intro", "Conclusion"]},
                        ),
                        ToolCall(id="s1", name="write_section", arguments={"heading": "Intro", "content": "$$W(N) \\le N/2$$"}),
                        ToolCall(id="s2", name="write_section", arguments={"heading": "Conclusion", "content": "Done."}),
                    ],
                )
            return ChatResult(content="", tool_calls=[ToolCall(id="f1", name="finalize_paper", arguments={})])

    loop = PaperAgentLoop(
        report_text="# Report\n\nSummary.",
        question="Waste bounds?",
        llm=CaptureLLM(),
        store=store,
        max_turns=6,
    )
    out = loop.run()
    assert "# KG Paper" in out
    assert seen_prompts
    prompt = seen_prompts[0]
    assert "=== KNOWLEDGE GRAPH STRUCTURAL BRIEF ===" in prompt
    assert "CONTRADICTS" in prompt
    assert "WallTrapClaim" in prompt
    assert "`W(N)`" in prompt
    assert "BENCHMARKS" in prompt

    # Relational query_graph tool supports relation / src_kind / dst_kind / hops=2 filters
    q_res = json.loads(
        loop._dispatch_tool(
            "query_graph",
            {"relation": "CONTRADICTS", "src_kind": "Theorem", "dst_kind": "Theorem", "hops": 2},
        )
    )
    assert q_res["count"] >= 1
    names = {n["name"] for n in q_res["nodes"]}
    assert "UpperBoundThm" in names or "WallTrapClaim" in names
    assert all("two_hop" in n for n in q_res["nodes"])

    # find_graph_paths tool finds multi-hop connecting chains across concepts
    p_res = json.loads(
        loop._dispatch_tool(
            "find_graph_paths",
            {"source": "WallTrapClaim", "target": "W(N)", "max_hops": 4},
        )
    )
    assert p_res["count"] >= 1
    assert any("UpperBoundThm" in p["chain"] for p in p_res["paths"])
    assert loop._dispatcher._kg_query_count == 2


def test_audit_manuscript_flags_coverage_gaps_and_clears_when_addressed(tmp_path):
    store = TaskStore(tmp_path / "cov.db")
    t1 = store.add_task("Hilbert Morton tie-breaking benchmark", "d", "research", 10, "verified", "o")
    store.set_result(t1.id, "Hilbert beats Morton.")
    t2 = store.add_task("Pearl exponential recurrence bound", "d", "research", 9, "verified", "o")
    store.set_result(t2.id, "Exact 2^k recurrence.")
    t3 = store.add_task("Martelli inconsistency detector predicate", "d", "research", 8, "verified", "o")
    store.set_result(t3.id, "Detector finds inconsistent edges.")
    t4 = store.add_task("Path rigidity violation magnitude lemma", "d", "research", 7, "verified", "o")
    store.set_result(t4.id, "Violation magnitude controls re-expansions.")

    loop = PaperAgentLoop(report_text=SAMPLE_REPORT, question="Q?", store=store)
    loop.manuscript.title = "Draft Paper"
    loop.manuscript.abstract = "Abstract."
    loop.manuscript.outline = ["Introduction", "Conclusion"]
    loop.manuscript.sections = {
        "Introduction": "We analyze Hilbert Morton tie-breaking and Pearl exponential recurrence.\n\n$$W(N) \\le N/2$$\n",
        "Conclusion": "Martelli detector is confirmed.",
    }
    loop.manuscript.references = ['Deligne, Pierre. "The Hodge Conjecture." AMS, 2006.']

    audit1 = loop._audit_manuscript()
    assert audit1["status"] == "PASS"
    assert any("Potential coverage gaps" in w and "Path rigidity" in w for w in audit1["warnings"])

    # Addressing the missed branch clears the coverage gap warning
    loop.manuscript.sections["Conclusion"] += "\nPath rigidity and violation magnitude bound re-expansions."
    audit2 = loop._audit_manuscript()
    assert not any("Potential coverage gaps" in w for w in audit2["warnings"])


def test_body_first_pending_order_and_set_abstract_tool():
    loop = PaperAgentLoop(report_text=SAMPLE_REPORT, question="Q?")
    out = json.loads(
        loop._dispatch_tool(
            "set_outline",
            {
                "title": "Body-First Paper",
                "sections": ["1. Introduction", "2. Theory", "3. Evaluation", "Conclusion"],
            },
        )
    )
    assert out["ok"] is True
    assert out["pending_body_sections"] == ["2. Theory", "3. Evaluation"]
    # Body sections are ordered before Introduction and Conclusion
    assert out["pending_sections"] == ["2. Theory", "3. Evaluation", "1. Introduction", "Conclusion"]
    assert loop.manuscript.abstract == ""

    # Audit flags missing abstract pointing to set_abstract
    audit1 = loop._audit_manuscript()
    assert any("set_abstract" in i for i in audit1["issues"])

    # Draft body + refs, then Intro, Conclusion, and Abstract via set_abstract
    loop._dispatch_tool("write_section", {"heading": "2. Theory", "content": "$$a^2 + b^2 = c^2$$"})
    loop._dispatch_tool("write_section", {"heading": "3. Evaluation", "content": "Benchmarks pass."})
    loop._dispatch_tool("set_references", {"references": ['Deligne, Pierre. "The Hodge Conjecture." AMS, 2006.']})
    assert loop.manuscript.pending_sections() == ["1. Introduction", "Conclusion"]

    loop._dispatch_tool("write_section", {"heading": "1. Introduction", "content": "Intro grounded in body."})
    loop._dispatch_tool("write_section", {"heading": "Conclusion", "content": "Conclusion grounded in body."})
    abs_res = json.loads(loop._dispatch_tool("set_abstract", {"abstract": "Final abstract grounded in body."}))
    assert abs_res["ok"] is True
    assert loop.manuscript.abstract == "Final abstract grounded in body."
    assert loop._audit_manuscript()["status"] == "PASS"


def test_stage0_5_cross_task_synthesis_memo_injected(tmp_path):
    store = TaskStore(tmp_path / "synth.db")
    for i in range(1, 5):
        t = store.add_task(f"Branch {i} finding", "d", "research", 10 - i, "verified", "o")
        store.set_result(t.id, f"Result for branch {i} with formula W(N) = N/2.")

    seen_prompts: list[str] = []

    class SynthLLM:
        def chat(self, messages, **_kw):
            sys_msg = messages[0]["content"]
            if "Senior Research Strategist" in sys_msg:
                return "## Thesis Spine\nUnified geometric invariant explains all four branches."
            return "Batch digest covering branches 1-4."

        def chat_tools(self, messages, tools, **_kw):
            if not seen_prompts:
                seen_prompts.append(messages[-1]["content"])
                return ChatResult(
                    content="",
                    tool_calls=[
                        ToolCall(
                            id="o1",
                            name="set_outline",
                            arguments={"title": "Synthesized Paper", "sections": ["1. Introduction", "2. Analysis", "Conclusion"]},
                        ),
                        ToolCall(id="s2", name="write_section", arguments={"heading": "2. Analysis", "content": "$$W(N)=N/2$$"}),
                        ToolCall(id="s1", name="write_section", arguments={"heading": "1. Introduction", "content": "Intro."}),
                        ToolCall(id="s3", name="write_section", arguments={"heading": "Conclusion", "content": "Done."}),
                        ToolCall(id="a1", name="set_abstract", arguments={"abstract": "Unified abstract."}),
                    ],
                )
            return ChatResult(content="", tool_calls=[ToolCall(id="f1", name="finalize_paper", arguments={})])

    loop = PaperAgentLoop(
        report_text="# Report\n\nSummary.",
        question="Unified waste bounds?",
        llm=SynthLLM(),
        store=store,
        max_turns=8,
    )
    out = loop.run()
    assert "# Synthesized Paper" in out
    assert "Unified geometric invariant" in loop.synthesis_memo
    assert seen_prompts and "=== STAGE 0.5: CROSS-TASK SYNTHESIS & NOVEL-LINK MEMO ===" in seen_prompts[0]


def test_stage0_batching_groups_dag_lineages_and_kg_affinity(tmp_path):
    store = TaskStore(tmp_path / "batch_group.db")
    # Wave 1: parent A (prio 10) -> child A2 (prio 1, low priority!)
    t_a1 = store.add_task("Wall proof parent", "d", "planner", 10, "verified", "o")
    store.set_result(t_a1.id, "A1 " * 400)
    t_a2 = store.add_task("Wall proof audit child", "d", "reviewer", 1, "verified", "o")
    store.set_result(t_a2.id, "A2 " * 400)
    store.add_dependencies(t_a2.id, [t_a1.id])

    # Unrelated task U (higher priority than A2 and B1!)
    t_u = store.add_task("Unrelated Hilbert task", "d", "research", 9, "verified", "o")
    store.set_result(t_u.id, "U " * 900)

    # Wave 2: separate task B1 (prio 2) with NO DAG edge to A1, but shares KG Theorem M*(N)
    t_b1 = store.add_task("Large-N Wall execution", "d", "code", 2, "verified", "o")
    store.set_result(t_b1.id, "B1 " * 400)

    store.ingest_kg_payload(
        t_a1.id,
        {"nodes": [{"name": "M*(N)", "kind": "Theorem", "summary": "Top-gap wall"}], "edges": []},
    )
    store.ingest_kg_payload(
        t_b1.id,
        {
            "nodes": [{"name": "WallBench", "kind": "Experiment", "summary": "Executes M*(N)"}],
            "edges": [{"src": "WallBench", "src_kind": "Experiment", "relation": "BENCHMARKS", "dst": "M*(N)", "dst_kind": "Theorem"}],
        },
    )

    loop = PaperAgentLoop(report_text="# Report\n\nSummary.", question="Q?", store=store)
    tasks = loop._verified_tasks_list()
    # Budget fits ~3 small tasks (A1 + A2 + B1 = ~3800 chars) but NOT all 4 (~5700 chars)
    batches = loop._batch_tasks_by_budget(tasks, char_budget=4200)
    assert len(batches) == 2

    # Batch 1 must keep DAG lineage [A1, A2] in parent->child order AND pull KG-linked B1 ahead of unrelated U!
    b1_ids = [t["id"] for t in batches[0]]
    b2_ids = [t["id"] for t in batches[1]]
    assert b1_ids == [t_a1.id, t_a2.id, t_b1.id]
    assert b2_ids == [t_u.id]


def test_paper_metadata_files_and_config_options(tmp_path):
    store = TaskStore(tmp_path / "meta.db")
    t1 = store.add_task("Theorem A proof", "desc", "research", 10, "verified", "o")
    store.set_result(t1.id, "Proved Theorem A using Symbol X.")
    t2 = store.add_task("Experiment B benchmark", "desc", "code", 9, "verified", "o")
    store.set_result(t2.id, "Verified Symbol X empirically.")
    t3 = store.add_task("Refutation C check", "desc", "reviewer", 8, "verified", "o")
    store.set_result(t3.id, "Refuted alternative claim about Symbol X.")

    store.ingest_kg_payload(
        t1.id,
        {
            "nodes": [
                {"name": "TheoremA", "kind": "Theorem", "summary": "Main theorem"},
                {"name": "SymbolX", "kind": "Symbol", "summary": "Key invariant"},
            ],
            "edges": [
                {"src": "TheoremA", "src_kind": "Theorem", "relation": "USES_SYMBOL", "dst": "SymbolX", "dst_kind": "Symbol"},
            ],
        },
    )
    store.ingest_kg_payload(
        t2.id,
        {
            "nodes": [
                {"name": "ExperimentB", "kind": "Experiment", "summary": "Empirical check"},
            ],
            "edges": [
                {"src": "ExperimentB", "src_kind": "Experiment", "relation": "TESTS", "dst": "SymbolX", "dst_kind": "Symbol"},
            ],
        },
    )

    seen_temps: list[tuple[str, float | None]] = []
    turn = {"n": 0}

    class MetaLLM:
        def chat(self, messages, temperature=None, **_kw):
            seen_temps.append(("chat", temperature))
            sys_m = messages[0]["content"]
            if "Paper Architect" in sys_m:
                return "# Metadata Paper\n\n## 1. Introduction\n### 1.1 Overview\n- Scope\n## 2. Results\n### 2.1 Invariant X\n- $$X=1$$\n## Conclusion\n"
            return "Stage 0 digest for tasks."

        def chat_tools(self, messages, tools, temperature=None, **_kw):
            seen_temps.append(("chat_tools", temperature))
            turn["n"] += 1
            if turn["n"] == 1:
                return ChatResult(
                    content="",
                    tool_calls=[
                        ToolCall(
                            id="o1",
                            name="set_outline",
                            arguments={"title": "Metadata Paper", "sections": ["Introduction", "Results", "Conclusion"]},
                        ),
                        ToolCall(id="s1", name="write_section", arguments={"heading": "Results", "content": "$$X = 1$$"}),
                        ToolCall(id="s2", name="write_section", arguments={"heading": "Introduction", "content": "Intro."}),
                        ToolCall(id="s3", name="write_section", arguments={"heading": "Conclusion", "content": "Done."}),
                        ToolCall(id="a1", name="set_abstract", arguments={"abstract": "Metadata paper abstract."}),
                    ],
                )
            if turn["n"] == 2:
                return ChatResult(content="", tool_calls=[ToolCall(id="f1", name="finalize_paper", arguments={})])
            if turn["n"] == 3:
                return ChatResult(
                    content="Addressed Reviewer #2: strengthened Results with explicit invariant discussion.",
                    tool_calls=[
                        ToolCall(id="s4", name="write_section", arguments={"heading": "Results", "content": "$$X = 1$$\nStrengthened proof."}),
                    ],
                )
            return ChatResult(content="", tool_calls=[ToolCall(id="f2", name="finalize_paper", arguments={})])

    artefacts_dir = tmp_path / "artefacts"
    loop = PaperAgentLoop(
        report_text="# Compiled Report\n\nSummary.",
        question="What is X?",
        llm=MetaLLM(),
        store=store,
        artefacts_path=str(artefacts_dir),
        max_turns=8,
        kg_hops=3,
        thread_num=2,
        temperature=0.15,
    )
    out = loop.run()
    assert "# Metadata Paper" in out
    assert loop.kg_hops == 3
    assert loop.thread_num == 2
    assert loop.temperature == 0.15

    # Every LLM call should have received the configured temperature override
    assert seen_temps
    assert all(t == 0.15 for _, t in seen_temps)

    # All metadata inspection files should exist in both paper_metadata/ and versioned paper_metadata/v1/
    meta_dir = artefacts_dir / "paper_metadata"
    ver_dir = meta_dir / "v1"
    for d in (meta_dir, ver_dir):
        kg_file = d / "kg_structural_brief.md"
        outline_file = d / "outline.md"
        outline_critique_file = d / "outline_critique.md"
        audit_file = d / "audit_summary.json"
        reviewer_file = d / "mandatory_reviewer.md"
        batches_file = d / "stage0_batches.json"
        digest_file = d / "corpus_digest.md"
        synth_file = d / "synthesis_memo.md"
        trace_file = d / "turn_trace.jsonl"
        refs_file = d / "references_audit.json"
        summary_file = d / "run_summary.json"

        assert kg_file.exists()
        kg_txt = kg_file.read_text(encoding="utf-8")
        assert "Graph totals:" in kg_txt
        assert "SymbolX" in kg_txt

        assert outline_file.exists()
        outline_txt = outline_file.read_text(encoding="utf-8")
        assert "# Metadata Paper" in outline_txt
        assert "Metadata paper abstract." in outline_txt
        assert "1. Introduction" in outline_txt
        assert "Detailed Hierarchical Blueprint (Stage 0.75)" in outline_txt

        assert outline_critique_file.exists()
        assert "Stage 0.75 Iterative Outline Refinement" in outline_critique_file.read_text(encoding="utf-8")

        assert audit_file.exists()
        audit_data = json.loads(audit_file.read_text(encoding="utf-8"))
        assert audit_data["latest"]["status"] == "PASS"
        assert len(audit_data["history"]) >= 1

        assert reviewer_file.exists()
        rev_txt = reviewer_file.read_text(encoding="utf-8")
        assert "Mandatory Reviewer #2 Self-Critique" in rev_txt
        assert "Addressed Reviewer #2" in rev_txt

        assert batches_file.exists()
        batches_data = json.loads(batches_file.read_text(encoding="utf-8"))
        assert batches_data["total_tasks"] == 3
        assert batches_data["batch_count"] == 1
        assert len(batches_data["batches"]) == 1

        assert digest_file.exists()
        assert "Stage 0 digest" in digest_file.read_text(encoding="utf-8")

        assert synth_file.exists()
        assert synth_file.read_text(encoding="utf-8").strip()

        assert trace_file.exists()
        trace_lines = [json.loads(ln) for ln in trace_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(trace_lines) == 4
        assert trace_lines[0]["phase"] == "drafting"
        assert trace_lines[-1]["phase"] == "critique"

        assert refs_file.exists()
        refs_data = json.loads(refs_file.read_text(encoding="utf-8"))
        assert "final_references" in refs_data

        assert summary_file.exists()
        summary_data = json.loads(summary_file.read_text(encoding="utf-8"))
        assert summary_data["version"] == 1
        assert summary_data["turns_used"] == 4
        assert summary_data["max_turns"] == 8
        assert summary_data["kg_hops"] == 3
        assert summary_data["thread_num"] == 2
        assert summary_data["temperature"] == 0.15
        assert summary_data["verified_tasks"] == 3
        assert summary_data["finished_reason"] == "finalized"
        assert summary_data["final_audit_status"] == "PASS"


def test_read_batch_digest_and_audit_heading_math_checks():
    loop = PaperAgentLoop(report_text=SAMPLE_REPORT, question="Q?")
    loop.stage0_batches = [
        {
            "batch": 1,
            "task_count": 2,
            "task_ids": [1, 2],
            "titles": ["Comb Wall", "ALT Landmarks"],
            "input_chars": 12000,
            "digest_chars": 42,
            "digest": "Comb Wall achieves W = N/6 against 4-ALT.",
        }
    ]

    listing = json.loads(loop._dispatch_tool("read_batch_digest", {}))
    assert listing["batch_count"] == 1
    assert listing["batches"][0]["task_ids"] == [1, 2]

    detail = json.loads(loop._dispatch_tool("read_batch_digest", {"batch_id": 1}))
    assert "W = N/6" in detail["digest"]

    # Audit flags flat ## headings inside sections and \[...\] delimiters
    loop.manuscript.title = "T"
    loop.manuscript.abstract = "Abs."
    loop.manuscript.outline = ["1. Introduction", "Conclusion"]
    loop.manuscript.sections = {
        "1. Introduction": "## 1.1 Flattened\n\n\\[W = N/6\\]\n",
        "Conclusion": "Done.",
    }
    loop.manuscript.references = ['Deligne, Pierre. "The Hodge Conjecture." AMS, 2006.']
    aud = loop._audit_manuscript()
    assert any("level-2 (`##`)" in w for w in aud["warnings"])
    assert any("`\\[...\\]`" in w for w in aud["warnings"])


def test_edit_section_blueprint_fidelity_and_citation_symmetry():
    loop = PaperAgentLoop(report_text=SAMPLE_REPORT, question="Q?")
    loop.outline_blueprint = (
        "# Paper\n\n## 1. Introduction\n### 1.1 Motivation\n"
        "## 2. Analysis\n### 2.1 Morton Space-Filling Curves\n### 2.2 Comb Wall Bounds\n"
    )
    loop._dispatch_tool("set_outline", {"title": "Test", "sections": ["1. Introduction", "2. Analysis", "Conclusion"]})
    loop._dispatch_tool("write_section", {"heading": "1. Introduction", "content": "As shown by Pohl (1970), waste varies.\n\n$$W = N/2$$\n"})
    loop._dispatch_tool("write_section", {"heading": "2. Analysis", "content": "### 2.2 Comb Wall Bounds\nComb wall reaches $N/6$."})
    loop._dispatch_tool("write_section", {"heading": "Conclusion", "content": "Done."})
    loop._dispatch_tool("set_abstract", {"abstract": "Concise abstract."})
    loop._dispatch_tool("set_references", {"references": ['Deligne, Pierre. "The Hodge Conjecture." AMS, 2006.']})

    aud1 = loop._audit_manuscript()
    # Flags missing planned subsection (Morton Space-Filling Curves), uncited Deligne, and missing Pohl (1970)
    assert any("Morton Space-Filling Curves" in w for w in aud1["warnings"])
    assert any("Uncited bibliography entries" in w for w in aud1["warnings"])
    assert any("Pohl (1970)" in w for w in aud1["warnings"])

    # Surgical edit_section fixes section 2 without rewriting everything
    ed_err = json.loads(loop._dispatch_tool("edit_section", {"heading": "2. Analysis", "old_text": "NONEXISTENT", "new_text": "x"}))
    assert ed_err["ok"] is False

    ed_ok = json.loads(
        loop._dispatch_tool(
            "edit_section",
            {
                "heading": "2. Analysis",
                "old_text": "Comb wall reaches $N/6$.",
                "new_text": "Comb wall reaches $N/6$.\n\n### 2.1 Morton Space-Filling Curves\nMorton Z-order tie-breaking.",
            },
        )
    )
    assert ed_ok["ok"] is True
    assert "Morton Z-order" in loop.manuscript.sections["2. Analysis"]

    aud2 = loop._audit_manuscript()
    assert not any("Morton Space-Filling Curves" in w for w in aud2["warnings"])


def test_outline_early_stop_and_independent_reviewer(tmp_path):
    store = TaskStore(tmp_path / "ind_rev.db")
    for i in range(1, 4):
        t = store.add_task(f"Task {i} theorem", "desc", "research", 10 - i, "verified", "o")
        store.set_result(t.id, f"Proved theorem {i} with W=N/2.")

    chat_calls: list[str] = []

    class EarlyStopLLM:
        def chat(self, messages, **_kw):
            sys_m = messages[0]["content"]
            chat_calls.append(sys_m[:80])
            if "Area Chair / Outline Critic" in sys_m:
                return "APPROVED — all branches, theorems, and tables are covered."
            if "External Reviewer #2" in sys_m:
                return "1. Defect: Conclusion should state exact bound W = N/2."
            if "Paper Architect" in sys_m:
                return "# Blueprint\n\n## 1. Introduction\n### 1.1 Overview\n- Claims\n## 2. Theory\n### 2.1 Bounds\n- W=N/2\n## Conclusion\n"
            return "Digest / memo."

        def chat_tools(self, messages, tools, **_kw):
            if not hasattr(self, "_n"):
                self._n = 0
            self._n += 1
            if self._n == 1:
                return ChatResult(
                    content="",
                    tool_calls=[
                        ToolCall(id="o1", name="set_outline", arguments={"title": "P", "sections": ["1. Introduction", "2. Theory", "Conclusion"]}),
                        ToolCall(id="s1", name="write_section", arguments={"heading": "2. Theory", "content": "$$W = N/2$$"}),
                        ToolCall(id="s2", name="write_section", arguments={"heading": "1. Introduction", "content": "Intro."}),
                        ToolCall(id="s3", name="write_section", arguments={"heading": "Conclusion", "content": "Done."}),
                        ToolCall(id="a1", name="set_abstract", arguments={"abstract": "Abs."}),
                    ],
                )
            return ChatResult(content="", tool_calls=[ToolCall(id=f"f{self._n}", name="finalize_paper", arguments={})])

    art = tmp_path / "art"
    loop = PaperAgentLoop(
        report_text="# Report\n\nSummary.",
        question="Q?",
        llm=EarlyStopLLM(),
        store=store,
        artefacts_path=str(art),
        max_turns=8,
        outline_passes=4,
    )
    loop.run()
    # Outline critic returned APPROVED on pass 2, so critic should only have been called once (not 3 times!)
    critic_calls = [c for c in chat_calls if "Area Chair / Outline Critic" in c]
    assert len(critic_calls) == 1
    # Independent Reviewer #2 report must appear in mandatory_reviewer.md
    rev_txt = (art / "paper_metadata" / "v1" / "mandatory_reviewer.md").read_text(encoding="utf-8")
    assert "Independent External Referee Report (Fresh Context)" in rev_txt
    assert "Conclusion should state exact bound W = N/2" in rev_txt


def test_stage0_single_worker_reviews_all_batches(tmp_path):
    """Regression: thread_num=1 with multiple batches must review EVERY batch, not just batch 1."""
    from erebor.paper.loop import PaperAgentLoop
    from erebor.store.db import TaskStore

    store = TaskStore(tmp_path / "single_worker.db")
    created_ids: list[int] = []
    for i in range(1, 10):
        t = store.add_task(f"Task {i}", f"Goal {i}", "research", 10, "verified", "o")
        store.set_result(t.id, f"Finding {i}: " + ("detail " * 450))
        created_ids.append(t.id)

    class SimpleLLM:
        def __init__(self) -> None:
            self.config = type("_C", (), {"max_input_tokens": 5000, "max_output_tokens": 2048, "reasoning_effort": ""})()

        def chat(self, messages, **_kw):
            return f"Digest: {messages[-1]['content'][:80]}"

    loop = PaperAgentLoop(
        report_text="# Report\n\nSummary.",
        question="Q?",
        llm=SimpleLLM(),
        store=store,
        artefacts_path=str(tmp_path / "art"),
        thread_num=1,
    )
    tasks = loop._verified_tasks_list()
    digest = loop._review_all_tasks(tasks)
    assert loop._batch_count >= 2
    assert loop.reviewed_task_ids == set(created_ids)
    assert len(loop.stage0_batches) == loop._batch_count
    assert digest.strip()


def test_stage0_retries_transient_error_and_preserves_partial_batches(tmp_path):
    """Stage 0 must retry transient LLMConnectionError per batch and preserve completed batches if one fails."""
    from erebor.llm import LLMConnectionError
    from erebor.paper.loop import PaperAgentLoop
    from erebor.store.db import TaskStore

    store = TaskStore(tmp_path / "stage0_resilience.db")
    created_ids: list[int] = []
    for i in range(1, 13):
        t = store.add_task(f"Task {i}", f"Goal {i}", "research", 10, "verified", "o")
        store.set_result(t.id, f"Finding F{i}: " + ("detail " * 450))
        created_ids.append(t.id)

    attempts: dict[str, int] = {}

    class FlakyBatchLLM:
        def __init__(self) -> None:
            self.config = type("_C", (), {"max_input_tokens": 5000, "max_output_tokens": 2048, "reasoning_effort": ""})()

        def chat(self, messages, **_kw):
            user_text = messages[-1]["content"]
            # Identify batch number from header "Batch X/Y"
            import re

            m = re.search(r"Batch (\d+)/(\d+)", user_text)
            key = f"batch-{m.group(1)}" if m else "consolidate"
            attempts[key] = attempts.get(key, 0) + 1
            # Batch 1 fails once with transient timeout, then succeeds on retry
            if key == "batch-1" and attempts[key] == 1:
                raise LLMConnectionError("http://llm", "APITimeoutError: Request timed out")
            # Batch 2 always fails with transient timeout (exhausts retries)
            if key == "batch-2":
                raise LLMConnectionError("http://llm", "APITimeoutError: Connection reset")
            # Master consolidation fails with timeout — must NOT discard the completed batch digests!
            if key == "consolidate":
                raise LLMConnectionError("http://llm", "APITimeoutError: Consolidation timed out")
            return f"Digest for {key}: verified results."

    events: list[tuple[str, str]] = []
    loop = PaperAgentLoop(
        report_text="# Report\n\nSummary.",
        question="Q?",
        llm=FlakyBatchLLM(),
        store=store,
        artefacts_path=str(tmp_path / "art"),
        thread_num=4,
        on_progress=lambda stage, msg, _md: events.append((stage, msg)),
    )
    loop._retry_backoff_base = 0.0
    tasks = loop._verified_tasks_list()
    digest = loop._review_all_tasks(tasks)

    # Batch 1 was retried and succeeded; batch 2 failed after retries but other batches were preserved
    assert attempts.get("batch-1", 0) == 2
    assert attempts.get("batch-2", 0) >= 2
    assert digest.strip()
    assert "Digest for batch-1" in digest
    # Completed tasks from non-failed batches are in reviewed_task_ids
    assert len(loop.reviewed_task_ids) > 0
    assert len(loop.reviewed_task_ids) < len(created_ids)
    # stage0_batches.json and corpus_digest.md were written
    assert (tmp_path / "art" / "paper_metadata" / "v1" / "stage0_batches.json").is_file()
    assert (tmp_path / "art" / "paper_metadata" / "v1" / "corpus_digest.md").is_file()


def test_chat_tools_retries_transient_connection_error(tmp_path):
    """A single transient LLMConnectionError in the main tool loop must be retried, not abort to fallback."""
    from erebor.llm import ChatResult, ChatToolCall, LLMConnectionError
    from erebor.paper.loop import PaperAgentLoop

    class FlakyToolLLM:
        def __init__(self) -> None:
            self.calls = 0
            self.last_finish_reason = "stop"
            self.config = type("_C", (), {"max_input_tokens": 32000, "max_output_tokens": 4096, "reasoning_effort": ""})()

        def chat(self, messages, **_kw):
            return "Digest."

        def chat_tools(self, messages, tools, **_kw):
            self.calls += 1
            if self.calls == 1:
                raise LLMConnectionError("http://llm", "APITimeoutError: transient blip")
            if self.calls == 2:
                return ChatResult(
                    content="",
                    tool_calls=[
                        ChatToolCall(id="o1", name="set_outline", arguments={"title": "Recovered Paper", "sections": ["Intro", "Conclusion"]}),
                        ChatToolCall(id="s1", name="write_section", arguments={"heading": "Intro", "content": "Body."}),
                        ChatToolCall(id="s2", name="write_section", arguments={"heading": "Conclusion", "content": "Done."}),
                        ChatToolCall(id="a1", name="set_abstract", arguments={"abstract": "Abs."}),
                    ],
                )
            return ChatResult(content="", tool_calls=[ChatToolCall(id=f"f{self.calls}", name="finalize_paper", arguments={})])

    llm = FlakyToolLLM()
    loop = PaperAgentLoop(
        report_text="# Report\n\nSummary.",
        question="Q?",
        llm=llm,
        artefacts_path=str(tmp_path / "art"),
        max_turns=8,
    )
    loop._retry_backoff_base = 0.0
    out = loop.run()
    assert "# Recovered Paper" in out
    assert llm.calls >= 3


def test_audit_manuscript_warns_missing_reference_code_block_and_prompt_rules(tmp_path):
    from erebor.prompts.orchestrator import DECIDE_COMPLETE_SYSTEM, EXPAND_SYSTEM
    from erebor.prompts.paper import PAPER_AGENT_SYSTEM_PROMPT, PAPER_SELF_CRITIQUE_TEMPLATE

    assert "BEAT-THE-BASELINE ITERATION" in EXPAND_SYSTEM
    assert "trivial or random baseline still outperforms" in DECIDE_COMPLETE_SYSTEM
    assert "Reference Algorithm / Function Listing" in PAPER_AGENT_SYSTEM_PROMPT
    assert "fenced code or pseudocode block" in PAPER_SELF_CRITIQUE_TEMPLATE

    loop = PaperAgentLoop(
        report_text="# Report\n\nSummary.",
        question="Discover a deterministic grid-generation function generate_grid(seed) maximizing A* waste.",
        llm=FakeToolLLM([]),
        artefacts_path=str(tmp_path / "art"),
    )
    loop.manuscript.title = "Adversarial Grid Generators"
    loop.manuscript.abstract = "Summary abstract."
    loop.manuscript.outline = ["Introduction", "Generator", "Conclusion"]
    loop.manuscript.sections = {
        "Introduction": "Intro prose.",
        "Generator": "Describes the generator in prose only.",
        "Conclusion": "Conclusion prose.",
    }
    audit1 = loop._audit_manuscript()
    assert any("fenced code or pseudocode block" in w for w in audit1["warnings"])

    # Once a fenced code block is added, the warning disappears
    loop.manuscript.sections["Generator"] = (
        "Reference implementation:\n\n```python\ndef generate_grid(seed: int, n: int):\n    return []\n```\n"
    )
    audit2 = loop._audit_manuscript()
    assert not any("fenced code or pseudocode block" in w for w in audit2["warnings"])













