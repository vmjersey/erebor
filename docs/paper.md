# Final Reports & Agentic Paper Generation

Erebor produces two distinct publication artifacts from verified research findings:

1. **Final Report (`/report` or `erebor publish`):** A structured Markdown compilation of an executive synthesis plus all `verified` task deliverables ordered by priority.
2. **Research Paper (`/paper` or `erebor paper`):** A structured, citation-audited research draft for human review and refinement, authored by a multi-turn, tool-using agent ([`src/erebor/paper/`](../src/erebor/paper/)) that outlines, drafts section-by-section, queries the Knowledge Graph and ChromaDB, verifies citations against arXiv/DOI/web sources, self-audits before finalizing, and writes `<artefacts_path>/paper.md` automatically. *(Requires a configured live `[llm] api_key` on the daemon; `POST /create-paper` returns `HTTP 503` otherwise.)*

---

## Triggering Reports & Papers

### Via CLI
```bash
# Compile the final Markdown report from all verified tasks and mark run 'answered'
erebor publish

# Run the 4-stage agentic paper author and save the manuscript to SQLite
erebor paper
```

> If `erebor paper` (or `/create-paper` on the dashboard) is called before a final report is published, Erebor automatically synthesizes a working report from all currently `verified` tasks.

### Via Dashboard
- **Dashboard (`/` or `/report`):** Click **Publish Report** in the Queue **Controls** panel, or open the **Report** tab (`/report` & `/paper` sub-tabs), set the desired **Max loops** (`max_turns`, defaulting to `[paper].max_turns` in `erebor.toml`), and click **Create research paper**.
- **`/paper`:** Displays live stage-by-stage progress (`review_corpus`, `kg_brief`, `synthesize_links`, `set_outline`, `write_section`, `query_graph`, `set_references`, `set_abstract`, `audit_manuscript`, etc.), renders live HTML previews as sections are completed, tracks every generated draft in a persistent **Paper History** table (`paper_versions`) with in-place version switching (`/paper/api?v=N`) and per-version downloads (`/paper/download?v=N`), and lets you re-generate with a custom **Max loops** count.

---

## How the Agentic Paper Author Works (`PaperAgentLoop`)

Powered by the daemon's `[llm]` configuration in `erebor.toml` and tunable `[paper].max_turns` (default `30`, overridable per run via the dashboard **Max loops** input or MCP `create_paper(max_turns=...)`), `PaperAgentLoop` runs a full-corpus synthesis and body-first authoring workflow:

```mermaid
flowchart LR
    S0["0. Full-Corpus Review & KG Brief<br/>_review_all_tasks (100% batches)<br/>KG 2-hop bridges & contradictions"]
    S05["0.5. Cross-Task Synthesis<br/>Thesis Spine · Unifying Invariants<br/>Theory-vs-Experiment Ledger"]
    S1["1. Outline<br/>set_outline(title, sections)"]
    S2A["2A/B. Body & Refs First<br/>read_task_results · query_graph(hops=2)<br/>find_graph_paths · write_section · set_references"]
    S2C["2C. Framing Last<br/>Introduction · Conclusion<br/>set_abstract"]
    S34["3/4. Reviewer #2 Critique & Finalize<br/>audit_manuscript · read_manuscript<br/>revise · finalize_paper"]

    S0 --> S05 --> S1 --> S2A --> S2C --> S34
    S34 -- "Issues / gaps found" --> S2A
```

### Pre-Authoring Synthesis Stages
- **Stage 0 — Dynamic Full-Corpus Review (`_review_all_tasks`) & KG Structural Brief (`_build_kg_structural_brief`):** Partitions **100%** of verified tasks into context-safe batches sized from `[llm].max_input_tokens`, consolidates them with a **Mandatory Coverage Checklist** (`[#id]` tags for every theorem, crossover constant, refutation, detector, and benchmark), and compiles a deterministic Knowledge Graph brief containing explicit `CONTRADICTS` triples, top-degree canonical `Symbol` hubs, 2-hop cross-task shared-formula bridges, contradiction propagation chains, and theory-vs-empirical coverage.
- **Stage 0.5 — Cross-Task Synthesis & Thesis Discovery (`_synthesize_cross_task_links`):** Synthesizes the Master Digest and KG Structural Brief into a focused **Synthesis Memo** proposing an overarching **Thesis Spine**, unifying mathematical/algorithmic invariants, cross-branch constraints, and a canonical theory-vs-experiment ledger so `set_outline` is organized around a scientific argument rather than a flat task catalog.
- **Body-First Drafting Order:** Core body sections and the deduplicated bibliography (`set_references`) are drafted **first** (with batched `read_task_results` pre-reads, display LaTeX `$$...$$`, and a Unified Cross-Mechanism Comparison Table); **Introduction**, **Conclusion**, and **Abstract (`set_abstract`)** are written **last** so every claim and number strictly matches the completed body.

### Available Paper-Author Tools

| Category | Tools |
| --- | --- |
| **Source Inspection** | `list_verified_tasks`, `read_task_result`, `read_task_results` (batch), `read_artefact`, `read_report_section`, `search_context` (ChromaDB + keyword fallback) |
| **Knowledge Graph Exploration** | `query_graph` (supports `kind`, `src_kind`, `relation`, `dst_kind`, and `hops=2` cross-task neighborhoods), `find_graph_paths(source, target, max_hops=4)` (multi-hop BFS connecting chains) |
| **External Citation Verification** | `arxiv_search`, `web_search` (deduplicated and budgeted; results are added to the verified citation corpus) |
| **Manuscript Authoring** | `set_outline` (`abstract` optional at Stage 1), `write_section`, `set_references`, `set_abstract`, `read_manuscript` |
| **Quality Assurance** | `audit_manuscript`, `finalize_paper` |

### Automated Scaffolding Stripping, Citation & Coverage Auditing

Before `finalize_paper` succeeds (and again during the mandatory Stage 3/4 Reviewer #2 Self-Critique pass), `audit_manuscript` runs programmatic checks:
1. **Structural completeness:** Verifies title, abstract (`set_abstract`), outline, and that every planned section (body sections first, then Introduction and Conclusion) has been drafted. If a model stops emitting tool calls early, `_complete_pending_sections()` automatically drafts the remaining sections.
2. **Scaffolding leak detection:** Strips and audits for internal multi-agent artifacts (`[orchestrator note: ...]`, `Success criterion:`, `REPLACES failed task`, `Task #123`, `ERROR: file not found`, `Verdict: PASS/FAIL`).
3. **Strict Citation & Placeholder Verification:**
   - References containing an **arXiv ID** (`XXXX.XXXXX` or `cat/NNNNNNN`) or **DOI** (`10.XXXX/...`) must match that exact identifier in the verified source corpus (report + verified tasks + `arxiv_search`/`web_search` results).
   - References without an arXiv ID or DOI must match both a substantive author/title token and the publication year (or at least 2 distinct substantive tokens).
   - Meta/placeholder commentary (e.g. `"full venue metadata not available in the run artefacts"`, `"venue unknown"`) fails the audit (`NEEDS_REVISION`).
4. **Non-Blocking Quality & Coverage Warnings:** Flags missing display equations (`$$...$$` / `\[...\]`), zero KG queries on rich graphs (`> 20` edges), and unread high-priority verified tasks whose distinctive title concepts do not appear in the draft (`_find_coverage_gaps()`).

### Version History
Every completed generation is saved to the SQLite `paper_versions` table (and written to `<artefacts_path>/paper.md`). On `/paper`, clicking any archived version switches the viewer and download link in-place without losing newer drafts.

### Fallback Modes

- **Models without native OpenAI `tool_calls`:** Automatically switches to a programmatic 4-stage LLM loop (`_run_staged_llm_loop`) using `llm.chat()`.
- **Offline / no `[llm].api_key` in `erebor.toml`:** Falls back to `generate_paper_deterministic()`, which compiles a clean, domain-agnostic paper directly from verified report sections, code blocks, tables, and extracted references.
