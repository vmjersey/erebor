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



