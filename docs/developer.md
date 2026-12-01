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
│   ├── __init__.py     # Auto-discovers `*.md` built-ins & resolves inline/file-backed skills (`load_skills`)
│   └── *.md            # Built-in Markdown skill files (proof_sanity_check, prior_context_check, etc.)
├── llm.py              # OpenAI-compatible LLM/embedding clients & persistent Budget tracker
├── podman_runner.py    # Stateless Podman container runner (`--network=none`)
├── paper.py            # 4-stage agentic paper author & arXiv/DOI citation auditor
├── logging.py          # App logger, stderr console tee & JSONL state-transition AuditLog
├── prompts/
│   ├── __init__.py     # Re-exports all centralized prompt constants
│   ├── agent.py        # Universal worker system prompt & turn/nudge/gate/finalization prompts
│   ├── orchestrator.py # Director/verifier/rewriter/completion/report system prompts
│   ├── kg.py           # Knowledge Graph extraction system prompt
│   ├── paper.py        # Paper Author system & stage prompts
│   └── skills.py       # Backwards-compatible re-export of `BUILTIN_SKILLS`
├── store/
│   ├── db.py           # SQLite WAL state machine, DAG queries, KG CRUD & ranked OR-search
│   ├── kg.py           # Typed Research Knowledge Graph LLM/heuristic extractor & normalizer
│   └── vectors.py      # Embedded ChromaDB vector store with paragraph-aligned chunking
├── tools/
│   ├── __init__.py     # Built-in tool registry (`BUILTIN_TOOLS`) & HTTP schema builder
│   ├── _http.py        # Shared HTTP GET helper, UA & output truncation
│   ├── arxiv.py        # arXiv Atom API search (`arxiv_search`) & ar5iv HTML/PDF fetch (`fetch_arxiv`)
│   ├── web_search.py   # DuckDuckGo HTML + Bing fallback (`web_search`)
│   ├── execute.py      # Podman Python execution wrapper (`execute`)
│   ├── readwrite.py    # Workdir-scoped `read` / `write` with read-only parent mounts
│   └── http.py         # Config-driven `[tools.<name>]` HTTP tool executor
└── dashboard/
    └── app.py          # FastAPI monitoring, DAG/KG visualizers, SSE streams & steering UI
```

---

## Key Conventions & Gotchas

### TOML Scoping & Config Split
- **Root scalar keys first:** In `erebor.toml`, `orchestrator.toml`, and `agent.toml`, root-level scalar keys (`sqlite_path`, `daemon_endpoint`, `max_requeues`, `max_decomposition_per_call`, etc.) **must appear above** any `[section]` headers (standard TOML table scoping).
- **Ownership & automatic syncing:**
  - `erebor.toml` owns daemon state, `[podman]`, `[budget]`, `[pricing.*]`, and `max_requeues` (and `[embeddings].api_key` falls back to `[llm].api_key` when empty).
  - `orchestrator.toml` owns decomposition/difficulty settings and `[[agent_types]]`, publishing `agent_types` (with custom `.md` skill contents embedded inline) to the daemon on startup via `set_agent_types`.
  - Workers (`agent.toml`) automatically inherit `[podman]`, `[pricing.*]`, and `[[agent_types]]` from the daemon on `register_agent` / `claim_task` (local `agent.toml` overrides win).
- **Environment variable overrides:** `EREBOR_CONFIG` (daemon), `EREBOR_ORCHESTRATOR_CONFIG` (orchestrator; falls back to `orchestrator.toml` if present, else `EREBOR_CONFIG`), `EREBOR_AGENT_CONFIG` (worker).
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

### Adding a Zero-Code HTTP Tool
Add a `[tools.<name>]` block to `agent.toml` with `type = "http"`, `url`, `method = "GET"`, `headers`, and `params` (`in = "query" | "path" | "header"`), then reference `<name>` in an agent type's `tools = [...]`.

### Adding a Reusable Skill
- **File-backed (no code changes):** Create a `.md` file and reference its path in `skills = [...]` on an `[[agent_types]]` entry in `orchestrator.toml`. The orchestrator reads and embeds its contents inline when publishing `agent_types` to the daemon, so remote workers receive it automatically.
- **Built-in:** Drop a new `<name>.md` file into [`src/erebor/skills/`](../src/erebor/skills/) — it is automatically discovered by filename stem into `BUILTIN_SKILLS` with no Python edits required.

---

## Optional Sandbox Image

To build or customize the scientific Python Podman image used by `code` and `planner` workers, edit [`Containerfile.sandbox`](../Containerfile.sandbox) and rebuild:

```bash
podman build -t erebor-sandbox:latest -f Containerfile.sandbox .
```
