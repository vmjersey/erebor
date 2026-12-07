# Developer Guide

This guide covers local development setup, running the test suite, codebase architecture, conventions, and how to extend Erebor with custom tools, skills, and agent roles.

---

## Development Setup

Requires **Python 3.11+**.

```bash
git clone https://github.com/<your-org>/erebor.git
cd erebor
python -m venv .venv && . .venv/bin/activate
pip install -e '.[dev]'
```

Editable install (`-e '.[dev]'`) installs `pytest`, `pytest-asyncio`, and registers all console entrypoints:

| Script | Target | Purpose |
| --- | --- | --- |
| `erebor` | `erebor.cli:erebor_main` | Unified CLI (`daemon`, `orchestrator`, `agent`, `status`, `budget`, `agents`, `publish`, `paper`, `end`) |
| `erebor-orchestrator` | `erebor.cli:orchestrator_main` | Standalone orchestrator entrypoint |
| `erebor-agent` | `erebor.cli:agent_main` | Standalone worker agent entrypoint |

The CLI module can also be invoked directly via `python -m erebor.cli <subcommand>`.

---

## Running Tests

```bash
pytest
```

- `pyproject.toml` configures `asyncio_mode = "auto"`, so async tests do not need explicit `@pytest.mark.asyncio` decorators.
- All unit and integration tests (`test_mcp_integration.py`, `test_daemon.py`, `test_orchestrator.py`, `test_dashboard.py`, etc.) spin up self-contained local `127.0.0.1` servers with faked LLM and embedding clients. No external API keys, network access, or Podman installation is required.
- Run a single module during iteration:
  ```bash
  pytest tests/test_orchestrator.py -q
  ```

---

## Codebase Layout

```text
src/erebor/
├── cli.py              # Unified CLI (`erebor`, `erebor-orchestrator`, `erebor-agent`)
├── config.py           # TOML config dataclasses & loaders (erebor/orchestrator/agent/problem)
├── daemon.py           # Daemon process wiring, startup recovery, MCP + dashboard threads
├── mcp_server.py       # Streamable HTTP MCP tools & resources
├── client.py           # Async/sync MCP client wrapper & background UsageReporter thread
├── orchestrator.py     # DAG decomposition, grounded expansion, concurrent verification & steering
├── agent_loop.py       # Worker harness, native tool loop, lease renewal & MCP artefact staging
├── agents.py           # LLM-facing OpenAI tool schema builder (`spec_for`)
├── skills/
│   ├── __init__.py     # Discovers `skills/<name>/SKILL.md` (strict YAML frontmatter) & built-in skills; progressive-disclosure catalog
│   └── *.md            # Built-in Markdown skill files (proof_sanity_check, prior_context_check, etc.)
├── llm.py              # OpenAI-compatible LLM/embedding clients & persistent Budget tracker
├── podman_runner.py    # Stateless Podman container runner (`--network=none`)
├── paper/
│   ├── __init__.py     # Public paper API re-exports
│   ├── manuscript.py   # PaperManuscript state, Markdown sanitization & reference extraction
│   ├── tools.py        # PAPER_TOOLS schemas & PaperToolDispatcher
│   └── loop.py         # 4-stage agentic PaperAgentLoop & write_paper_markdown
├── logging.py          # App logger, stderr console tee & JSONL state-transition AuditLog
├── prompts/
│   ├── __init__.py     # Re-exports all centralized prompt constants & resolvers
│   ├── agent.py        # Universal worker system prompt, turn nudges & `prompts/agents/` resolver
│   ├── orchestrator.py # Director/verifier/rewriter/completion/report prompts & `prompts/orchestrator/` resolver
│   ├── kg.py           # Knowledge Graph extraction prompt & `prompts/kg/` resolver
│   ├── paper.py        # Paper Author prompts & `prompts/paper/` resolver
│   └── skills.py       # Backwards-compatible re-export of `BUILTIN_SKILLS`
├── store/
│   ├── db.py           # SQLite WAL state machine, DAG queries, skill-usage aggregation & ranked OR-search
│   ├── kg.py           # Typed Research Knowledge Graph LLM/heuristic extractor & normalizer
│   ├── kg_store.py     # KnowledgeGraphStore SQLite persistence
│   ├── schema.py       # SQLite schema & migrations
│   └── vectors.py      # Embedded ChromaDB vector store with paragraph-aligned chunking
├── tools/
│   ├── __init__.py     # Built-in tool registry (`BUILTIN_TOOLS`) & HTTP schema builder
│   ├── _http.py        # Shared HTTP GET helper, UA & output truncation
│   ├── arxiv.py        # arXiv Atom API search (`arxiv_search`) & ar5iv HTML/PDF fetch (`fetch_arxiv`)
│   ├── web_search.py   # DuckDuckGo HTML + Bing fallback (`web_search`)
│   ├── execute.py      # Podman Python execution wrapper (`execute`)
│   ├── readwrite.py    # Workdir-scoped `read` / `write` with read-only parent mounts
│   ├── http.py         # Config-driven `[tools.<name>]` HTTP tool executor
│   └── mcp_client.py   # External MCP server manager (`[tools.<name>]` with `type = "mcp"`)
└── dashboard/
    ├── app.py          # FastAPI app factory wiring routers
    ├── context.py      # DashboardContext & thread-safe PaperJobRunner
    ├── rendering.py    # Shared HTML/Markdown/SVG helpers
    └── routers/        # Modular route handlers (queue, dag, agents, memory, analytics, reports, tasks)
```

---

## Key Conventions & Gotchas

### TOML Scoping & Config Split
- **Root scalar keys first:** In `erebor.toml`, `orchestrator.toml`, and `agent.toml`, root-level scalar keys (`sqlite_path`, `daemon_endpoint`, `max_requeues`, `max_decomposition_per_call`, etc.) **must appear above** any `[section]` headers (standard TOML table scoping).
- **Ownership & automatic syncing:**
  - `erebor.toml` owns daemon state, `[podman]`, `[budget]`, `[pricing.*]`, and `max_requeues` (and `[embeddings].api_key` falls back to `[llm].api_key` when empty).
  - `orchestrator.toml` owns decomposition/difficulty settings and `[[agent_types]]`, publishing `agent_types` (with custom `.md` skill contents embedded inline) to the daemon on startup via `set_agent_types`.
  - Workers (`agent.toml`) automatically inherit `[podman]`, `[pricing.*]`, and `[[agent_types]]` from the daemon on `register_agent` / `claim_task` (local `agent.toml` overrides win).
- **Environment variable overrides:** `EREBOR_CONFIG` (daemon), `EREBOR_ORCHESTRATOR_CONFIG` (orchestrator; falls back to `orchestrator.toml` if present, else `EREBOR_CONFIG`), `EREBOR_AGENT_CONFIG` (worker), `EREBOR_MCP_API_KEY` (optional fallback for `[mcp].api_key` and `daemon_api_key`).
- **Runtime paths:** `sqlite_path`, `artefacts_path`, `[vector_db].path`, and log paths resolve relative to each process's `cwd`, not the config file's directory.

### Task State Machine & Verified-Only Memory
- **States:** `proposed → queued → running → completed → verified` (`failed` and `removed` are terminal; dashboard **Requeue** can return `completed`/`failed`/`verified`/`removed` tasks to `queued`, clearing ChromaDB and KG entries).
- **Verified-only indexing:** Only `verified` tasks are embedded into ChromaDB (`search_context`) and extracted into the SQLite Knowledge Graph (`query_graph`).
- **Safe restarts:** Both daemon startup and orchestrator startup reclaim only **expired** `running` leases by default (`reset_expired_running()`), leaving live workers undisturbed. Pass `--reset-running` to `erebor orchestrator` to force-reset all `running` tasks.
- **Grounded DAG expansion:** The orchestrator only expands `verified` tasks whose true DAG depth (`task_dag_depth`) is below `max_decomposition_depth`, unless a human explicitly triggers **Generate more tasks** from the dashboard.

---

## Extending Erebor

### Adding a Built-In Tool
1. Implement `run_<name>(ctx: ToolContext, args: dict) -> str` in `src/erebor/tools/<name>.py`.
2. Register its OpenAI function schema and callable in `BUILTIN_TOOLS` inside [`src/erebor/tools/__init__.py`](../src/erebor/tools/__init__.py).
3. Add `<name>` to the `tools = [...]` list of any `[[agent_types]]` entry in `configs/orchestrator.toml`.
4. Add unit tests in `tests/test_tools.py`.

### Adding a Zero-Code HTTP or External MCP Tool
Add a `[tools.<name>]` block to `orchestrator.toml` with either:
- `type = "http"` (`url`, `method`, `headers`, `params` with `in = "query" | "path" | "header"`), or
- `type = "mcp"` (`transport = "http" | "stdio"`, `url` or `command` + `args`, optional `headers`, `ca_file`, `include_tools`, `exclude_tools`, `allowed_types`).

The orchestrator publishes `[tools.*]` to the daemon via `set_tool_configs` so all workers inherit them automatically; reference `<name>` in specific `[[agent_types]]` `tools = [...]` lists to restrict which roles receive it.

### Role (`[[agent_types]]`) vs. Skill (`SKILL.md`) — Rule of Thumb
- **Create a new Role (`[[agent_types]]`)** when tasks need a **different tool allowlist** (e.g. `execute` vs. web-only) or a **different Podman container image** (e.g. a GPU or domain-specific image).
- **Create a new Skill (`skills/<name>/SKILL.md`)** when you want **reusable domain rigor, workflows, or verification checklists** that any compatible role can load on demand via `load_skill` (or wire eagerly via `skills = [...]`).

### Adding a Reusable Skill
- **Directory skill (`skills/<name>/SKILL.md`, recommended):** Drop a folder under `[skills] dir` (default `skills/`) containing a `SKILL.md` with **required** YAML frontmatter (`name` and `description`). The recommended body structure uses `<mandates>`, `<workflow>`, and `<verification_gate>` blocks so agents follow crisp, auditable steps:

  ```markdown
  ---
  name: my-domain-skill
  description: "Concise trigger-oriented summary: what this skill enforces and when an agent should load it."
  ---

  <mandates>
  - Non-negotiable constraints the agent must follow when this skill is active.
  </mandates>

  <workflow>
  1. **Step 1**: Concrete action to take first.
  2. **Step 2**: Concrete analysis, tool call, or artifact write.
  </workflow>

  <verification_gate>
  Explicit exit condition the agent must verify before finishing the task.
  </verification_gate>
  ```

  - **Strict validation:** `Orchestrator` validates every `skills/<name>/SKILL.md` at startup and raises `ValueError` if frontmatter, `name`, `description`, or body is missing.
  - **On-demand:** Automatically discovered by the orchestrator, synced to all workers, listed in `AVAILABLE ON-DEMAND SKILLS`, and loadable via `load_skill(name)` (logged as `stage='skill'` and aggregated on `/analytics`). Write trigger-oriented `description`s ("Load when...") so the LLM picks them reliably.
  - **Wired (always-on):** Add `"my-domain-skill"` to `[[agent_types]] skills = [...]` or `[skills] global_skills = [...]` in `orchestrator.toml`.
  - **Scaffolding:** Run `erebor skills --export all` to export built-ins into `skills/<name>/SKILL.md` and `erebor prompts --export all` to export all system prompts into `prompts/{agents,orchestrator,paper,kg}/`.
- **Built-in:** Drop a `<name>.md` file (with YAML frontmatter) into [`src/erebor/skills/`](../src/erebor/skills/).

---

## Optional Sandbox Image

To build or customize the scientific Python Podman image used by `code` and `planner` workers, edit [`Containerfile.sandbox`](../Containerfile.sandbox) and rebuild:

```bash
podman build -t erebor-sandbox:latest -f Containerfile.sandbox .
```
