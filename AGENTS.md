# AGENTS.md

Long-running **daemon** (MCP server + task queue + SQLite state + ChromaDB + FastAPI dashboard) that a research question is submitted to. The **orchestrator** and **agents** are independent processes that connect to the daemon over MCP (Streamable HTTP). The orchestrator never spawns agents — each harness runs via `erebor agent` (or `erebor agent -n N` for parallel workers).

## Setup & run

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e '.[dev]'
cp configs/erebor.toml configs/orchestrator.toml configs/agent.toml .   # fill in api_key
printf 'question = "%s"\n' "..." > problem.toml
```

Requires three long-running processes (`erebor daemon`, `erebor orchestrator`, then `erebor agent [-n N]`) plus monitoring CLI. See [README.md](README.md) "Quick Start".

## Tests

```bash
pytest          # after `pip install -e '.[dev]'`; not runnable outside the venv
```

`pyproject.toml` sets `asyncio_mode = "auto"` — no explicit `@pytest.mark.asyncio` needed. Integration tests (`test_mcp_integration.py`, `test_daemon.py`, `test_orchestrator.py`) spin up real servers on `127.0.0.1` with faked LLM/embedding clients; they are self-contained and need no external services or Podman.

## Conventions / gotchas

- **TOML scoping:** in `erebor.toml`, `orchestrator.toml`, and `agent.toml`, root-level scalar keys MUST appear above any `[section]` headers (standard TOML table scoping).
- **Config split & syncing:** `erebor.toml` owns daemon state, `[podman]`, `[budget]`, `[pricing.*]`, and `max_requeues`; `orchestrator.toml` (also backwards-compatible with `erebor.toml`) owns decomposition/difficulty settings and `[[agent_types]]`, publishing `agent_types` to the daemon on startup (`set_agent_types`). Workers (`agent.toml`) automatically inherit `[podman]`, `[pricing.*]`, and `[[agent_types]]` from the daemon on `register_agent` / `claim_task` (local `agent.toml` overrides win) and support per-difficulty LLM overrides (`[llm.easy]`, `[llm.medium]`, `[llm.hard]`).
- **Runtime paths:** `sqlite_path`, `artefacts_path`, `vector_db.path`, and log paths resolve relative to `cwd`, not the config file's directory.
- **Task `state` machine:** `proposed → queued → running → completed → verified`. `failed` and `removed` are terminal (dashboard **Requeue** can return `completed`/`failed`/`verified`/`removed` tasks to `queued`, clearing ChromaDB/KG). Only `verified` tasks are indexed into ChromaDB (`search_context`) and the SQLite Research Knowledge Graph (`query_graph`).
- **Requeueing & release:** Only the orchestrator can requeue `completed`/`failed` tasks (escalating difficulty `easy → medium → hard` when `escalate_on_requeue = true`); an agent may only release its own `running` task (saving `partial_result.md`).
- **Tools & skills:** `search_context` (semantic search) and `query_graph` (canonical symbols/theorems/assumptions/algorithms/citations + 1-hop typed relations) are universally available to every agent; other tools are gated per `[[agent_types]]` `tools = [...]` (built-ins: `arxiv_search`, `fetch_arxiv`, `web_search`, `execute`, `read`, `write`; plus config-driven `[tools.<name>]` HTTP tools in `agent.toml`). Reusable prompt skills (`skills = [...]`, `src/erebor/skills/`) accept built-in `.md` skill names (`proof_sanity_check`, `prior_context_check`, `exact_theorem_verification`, `code_rigor_check`, `adversarial_boundary_audit`) or custom `.md` file paths.
- **Podman sandboxing:** LLM-generated code runs in a Podman container, never on the host (`src/erebor/podman_runner.py`), with default flags `--network=none`, `--memory=512m`, `--cpus=1`, task workdir at `/work`, and parent task artefacts mounted read-only at `/work/parents/task-<pid>`. Optional scientific Python image: `Containerfile.sandbox`.
- **Config env overrides:** `EREBOR_CONFIG` (daemon), `EREBOR_ORCHESTRATOR_CONFIG` (orchestrator; falls back to `orchestrator.toml` if present, else `EREBOR_CONFIG`), `EREBOR_AGENT_CONFIG` (agent).
- **Logs:** Each process defaults to its own log (`daemon.log`, `orchestrator.log`, `agent-<name>-<uid8>.log`); per-process `--log-file` overrides.

## Entrypoints

- `erebor` (`erebor.cli:erebor_main`) — unified CLI (`daemon`/`orchestrator`/`agent`/`status`/`budget`/`agents`/`publish`/`paper`/`end`).
- Standalone scripts: `erebor-orchestrator` (`erebor.cli:orchestrator_main`), `erebor-agent` (`erebor.cli:agent_main`).
- CLI module also usable via `python -m erebor.cli <subcommand>`.

## Layout (src/erebor/)

`cli.py` entrypoints; `config.py` TOML loaders; `llm.py` LLM/embeddings + Budget; `logging.py` app logger, console tee & JSONL audit log; `store/db.py` SQLite state machine & KG; `store/kg.py` typed KG extractor & canonical normalizer; `store/vectors.py` ChromaDB; `mcp_server.py` tools/resources; `client.py` Python MCP client; `agent_loop.py` agent harness; `agents.py` agent-type tool schema helpers; `skills/` built-in `.md` skills & loader; `tools/` tool registry (`arxiv.py` for `arxiv_search` & `fetch_arxiv`, `web_search.py`, `http.py`, `readwrite.py`, `execute.py`); `podman_runner.py`; `orchestrator.py`; `paper.py` agentic paper author; `daemon.py` wiring; `dashboard/app.py` FastAPI; `prompts/` centralized LLM prompts (`agent.py`, `orchestrator.py`, `kg.py`, `paper.py`, `skills.py`).
