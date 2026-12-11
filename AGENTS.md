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
- **Config split & syncing:** `erebor.toml` owns daemon state, `[podman]`, `[budget]`, `[pricing.*]`, `[paper].max_turns`, and `max_requeues` (and `erebor daemon` requires a valid `--problem problem.toml` with a root-level non-empty `question = "..."` string); `orchestrator.toml` (also backwards-compatible with `erebor.toml`) owns decomposition/difficulty settings, `[prompts]`, `[skills]`, `[tools.*]`, and `[[agent_types]]`, validating LLM connectivity (`ping`) and `SKILL.md` frontmatter at startup and publishing resolved prompts, wired/on-demand skills (`set_agent_types`), and tool configs (`set_tool_configs`) to the daemon. Workers (`agent.toml`) automatically inherit `[podman]`, `[pricing.*]`, `[[agent_types]]`, and `[tools.*]` (auto-discovering `type = "mcp"` servers) from the daemon on `register_agent` / `claim_task` and support per-difficulty LLM overrides (`[llm.easy]`, `[llm.medium]`, `[llm.hard]`) plus optional `ca_file` on all `[llm]` / `[embeddings]` configs.
- **Auto-pause & recovery:** Fatal worker LLM auth/quota errors (`401`/`402`/`403`) call `pause_run(auto=True)` and poll `client.ping()` every 30s (`_maybe_poll_llm_recovery`), calling `resume_run(auto_only=True)` once reachable without ever overriding manual pauses.
- **Paper authoring & human steering:** Paper generation runs Stage 0 full-corpus batch review + KG Structural Brief (2-hop bridges & contradictions) → Stage 0.5 Cross-Task Synthesis Memo → body & references first → Introduction, Conclusion & `set_abstract` last → Reviewer #2 self-critique, persisting every version in `paper_versions`. Human steering on `/orchestrator` (`orchestrator_messages`) supports custom `requested_count` tasks that bypass `max_decomposition_tasks`.
- **Runtime paths:** `sqlite_path`, `artefacts_path`, `vector_db.path`, and log paths resolve relative to `cwd`, not the config file's directory. `[prompts].dir`, `[skills].dir`, and `ca_file` resolve relative to the `.toml` file's directory (or absolute path).
- **Task `state` machine:** `proposed → queued → running → completed → verified`. `failed` and `removed` are terminal (dashboard **Requeue** can return `completed`/`failed`/`verified`/`removed` tasks to `queued`, clearing ChromaDB/KG). Only `verified` tasks are indexed into ChromaDB (`search_context`) and the SQLite Research Knowledge Graph (`query_graph`).
- **Requeueing & release:** Only the orchestrator can requeue `completed`/`failed` tasks (escalating difficulty `easy → medium → hard` when `escalate_on_requeue = true`); an agent may only release its own `running` task (saving `partial_result.md`).
- **Tools, prompts & skills:** `search_context`, `query_graph`, and (when on-demand skills exist) `load_skill` are universally available to agents; other tools are gated per `[[agent_types]]` `tools = [...]` (built-ins: `arxiv_search`, `fetch_arxiv`, `web_search`, `execute`, `read`, `write`; plus `[tools.<name>]` HTTP `type = "http"` and external MCP `type = "mcp"` servers in `orchestrator.toml`, synced to workers via `set_tool_configs`). Prompt overrides live in `prompts/{agents,orchestrator,paper,kg}/*.md` (`erebor prompts --export all`). Custom skills live in `skills/<name>/SKILL.md` with required YAML frontmatter (`name` and `description`) — unwired skills are exposed on-demand via `load_skill` (logged as `stage='skill'` and aggregated on `/analytics`), while wired `skills = [...]` / `global_skills` are eagerly injected.
- **Podman sandboxing:** LLM-generated code runs in a Podman container, never on the host (`src/erebor/podman_runner.py`), with default flags `--network=none`, `--memory=512m`, `--cpus=1`, task workdir at `/work`, and parent task artefacts mounted read-only at `/work/parents/task-<pid>`. Image/Podman infrastructure failures (`PodmanImageError` / `PodmanError` with `is_infra_error=True`) release the task back to `queued` with worker backoff (not `mark_failed`); script non-zero exits allow in-loop debugging but `mark_failed` if unrecovered. Optional scientific Python image: `Containerfile.sandbox`.
- **MCP API-key auth:** Optional `[mcp].api_key` in `erebor.toml` enforces `Authorization: Bearer <key>` / `X-API-Key: <key>` on `/mcp`; clients match via `daemon_api_key` in `orchestrator.toml` / `agent.toml` (or `EREBOR_MCP_API_KEY`).
- **Config env overrides:** `EREBOR_CONFIG` (daemon), `EREBOR_ORCHESTRATOR_CONFIG` (orchestrator; falls back to `orchestrator.toml` if present, else `EREBOR_CONFIG`), `EREBOR_AGENT_CONFIG` (agent), `EREBOR_MCP_API_KEY` (MCP auth key fallback).
- **Logs:** Each process defaults to its own log (`daemon.log`, `orchestrator.log`, `agent-<name>-<uid8>.log`); per-process `--log-file` overrides.

## Entrypoints

- `erebor` (`erebor.cli:erebor_main`) — unified CLI (`daemon`/`orchestrator`/`agent`/`status`/`budget`/`agents`/`publish`/`paper`/`prompts`/`skills`/`end`).
- Standalone scripts: `erebor-orchestrator` (`erebor.cli:orchestrator_main`), `erebor-agent` (`erebor.cli:agent_main`).
- CLI module also usable via `python -m erebor.cli <subcommand>`.

## Layout (src/erebor/)

`cli.py` entrypoints; `config.py` TOML loaders; `llm.py` LLM/embeddings + Budget; `logging.py` app logger, console tee & JSONL audit log; `store/` (`db.py`, `kg.py`, `kg_store.py`, `schema.py`, `vectors.py`); `mcp_server.py` tools/resources; `client.py` Python MCP client; `agent_loop.py` & `agent_workspace.py` agent harness; `agents.py` tool schema helpers; `skills/` `SKILL.md` loader & built-ins; `tools/` tool registry (`arxiv.py`, `web_search.py`, `http.py`, `readwrite.py`, `execute.py`); `podman_runner.py`; `orchestrator.py` & `decomposition.py`; `paper/` (`manuscript.py`, `tools.py`, `loop.py`) agentic paper author; `daemon.py` & `supervisor.py`; `dashboard/` (`app.py`, `context.py`, `rendering.py`, `routers/`); `prompts/` (`agent.py`, `orchestrator.py`, `kg.py`, `paper.py`, `skills.py`).
