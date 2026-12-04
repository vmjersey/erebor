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
- **Dashboard (`/` or `/report`):** Click **Publish Report** in the Queue **Controls** panel, or open the **Report** tab (`/report` & `/paper` sub-tabs) and click **Create research paper**.
- **`/paper`:** Displays live stage-by-stage progress (`set_outline`, `write_section`, `query_graph`, `audit_manuscript`, etc.), renders live HTML previews as sections are completed, and provides **Download Paper (.md)** and **Re-generate paper**.

---

## How the Agentic Paper Author Works (`PaperAgentLoop`)

Powered by the daemon's `[llm]` configuration in `erebor.toml`, `PaperAgentLoop` runs a 4-stage workflow (up to 30 tool turns):

```mermaid
flowchart LR
    S1["1. Explore & Outline<br/>list_verified_tasks · query_graph<br/>search_context · set_outline"]
    S2["2. Draft Sections<br/>read_task_result · read_artefact<br/>write_section · set_references"]
    S3["3. Audit & Critique<br/>audit_manuscript · read_manuscript<br/>arxiv_search · web_search"]
    S4["4. Revise & Finalize<br/>write_section · set_references<br/>finalize_paper"]

    S1 --> S2 --> S3 --> S4
    S3 -- "Issues found" --> S2
```

### Available Paper-Author Tools

| Category | Tools |
| --- | --- |
| **Source Inspection** | `list_verified_tasks`, `read_task_result`, `read_artefact`, `read_report_section`, `search_context` (ChromaDB + keyword fallback), `query_graph` (canonical KG symbols, theorems, assumptions, algorithms, citations) |
| **External Citation Verification** | `arxiv_search`, `web_search` (results are added to the verified citation corpus) |
| **Manuscript Authoring** | `set_outline`, `write_section`, `set_references`, `read_manuscript` |
| **Quality Assurance** | `audit_manuscript`, `finalize_paper` |

### Automated Scaffolding Stripping & Citation Auditing

Before `finalize_paper` succeeds, `audit_manuscript` runs programmatic checks:
1. **Structural completeness:** Verifies title, abstract, outline, and that every planned section (including Conclusion) has been drafted. If a model stops emitting tool calls early, `_complete_pending_sections()` automatically drafts the remaining sections.
2. **Scaffolding leak detection:** Strips and audits for internal multi-agent artifacts (`[orchestrator note: ...]`, `Success criterion:`, `REPLACES failed task`, `Task #123`, `ERROR: file not found`, `Verdict: PASS/FAIL`).
3. **Strict Citation Verification:**
   - References containing an **arXiv ID** (`XXXX.XXXXX` or `cat/NNNNNNN`) or **DOI** (`10.XXXX/...`) must match that exact identifier in the verified source corpus (report + verified tasks + `arxiv_search`/`web_search` results).
   - References without an arXiv ID or DOI (e.g., classic textbooks or pre-arXiv papers) must match both a substantive author/title token and the publication year (or at least 2 distinct substantive tokens).
   - Any unverified reference fails the audit (`NEEDS_REVISION`), prompting the agent to verify it via `arxiv_search`/`web_search` or remove it.

### Fallback Modes

- **Models without native OpenAI `tool_calls`:** Automatically switches to a programmatic 4-stage LLM loop (`_run_staged_llm_loop`) using `llm.chat()`.
- **Offline / no `[llm].api_key` in `erebor.toml`:** Falls back to `generate_paper_deterministic()`, which compiles a clean, domain-agnostic paper directly from verified report sections, code blocks, tables, and extracted references.
