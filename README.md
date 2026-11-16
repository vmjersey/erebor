# Swarm Automated Research Platform

A single long-running **daemon** hosts a central **MCP server** (a task queue, SQLite-backed
state, and an embedded ChromaDB vector store). The **orchestrator** and all **agents** are
separate processes that connect to this daemon over MCP (Streamable HTTP). A web **dashboard**
provides monitoring and limited user intervention. The platform researches **one user-provided
research question at a time**.

Built in Python with a single `pyproject.toml` and two config files: `swarm.toml` (daemon)
and `agent.toml` (agents).

## Architecture

```
                     swarm daemon (long-running server process)
   ┌────────────────────────────────────────────────────────────────┐
   │  SQLite store (tasks/agents/run/counters/task_usage)           │
   │  ChromaDB (semantic search over completed task context)        │
   │  Budget (token/money counters + pricing table)                 │
   │  MCP server (Streamable HTTP)   ── on 127.0.0.1:8000/mcp      │
   │  Dashboard (FastAPI)            ── on 127.0.0.1:8080           │
   └──────────▲────────────────▲────────────────────▲───────────────┘
              │                │                    │
      swarm-orchestrator   swarm-agent      `swarm status|budget|agents|publish|end` / web UI
      (MCP client)         (MCP client)                     (MCP client)
```

- The **queue** is the MCP server. Tasks carry an `ID`, `title`, `description`, `result`,
  `required_agent_type`, `priority`, and a `state` in
  `proposed → queued → running → completed → verified` (plus `incomplete` — only a *transient*
  marker while a completed task waits to be requeued or replaced — and `failed` — the terminal
  state for an original task that was superseded by follow-up sub-tasks or given up after
  `max_requeues`; `removed` is used for deletions).
- **Task dependencies**: the orchestrator decomposes the research question into a dependency
  tree (`depends_on` parents). A task is only claimable once every one of its parents reaches
  `verified`; when claimed, the verified outputs of its `depends_on` parents are automatically
  injected into the agent's prompt (`parent_results`) so downstream tasks build directly on
  parent findings. Until all parents are `verified`, a task stays `queued` and is marked
  **(blocked)** on the dashboard (or **(never runs)** if a parent is permanently dead in
  `failed`/`removed`/`incomplete` without replacements).
- The **run** carries a status surfaced by `swarm://run` and the `/run` page:
  `idle` → `running` → `answered` (final report published), or `ended` / `budget_exhausted`.
- Every proposed task is vetted by the **orchestrator**: it either approves it to `queued` or
  rejects/removes it.
- The orchestrator is the *only* actor that can move a `completed`/`failed` task back to
  `queued` (an agent may only *release* its own `running` task back to the queue).

## Quick start

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e '.[dev]'

# 1. configure
cp swarm.toml . && cp agent.toml .   # set llm/embeddings api keys

# 2. write the research question
printf 'question = "%s"\n' "Your research question here" > problem.toml

# 3. terminal 1: start the daemon armed with the problem (MCP server + queue + dashboard)
swarm daemon --config swarm.toml --problem problem.toml

# 4. terminal 2: start the orchestrator (queue management only; it never spawns agents)
swarm orchestrator --config swarm.toml

# 5. terminal 3+: launch agent harnesses manually (one process per agent)
swarm agent --config agent.toml

# 6. monitor / intervene
swarm status
swarm budget
swarm agents
swarm publish
swarm end
open http://127.0.0.1:8080
```

## CLI

One binary `swarm` with subcommands (also usable via `python -m swarm.cli <subcommand>`); `swarm-orchestrator` and `swarm-agent` also exist as standalone entrypoints.

| Command | Purpose |
| --- | --- |
| `swarm daemon [--config swarm.toml] [--problem problem.toml] [--log-file PATH]` | Run the MCP server + queue + dashboard. With `--problem`, arm the run (folded "submit"). Server-only: it does not run the orchestrator. |
| `swarm orchestrator [--config swarm.toml] [--log-file PATH]` | Run the orchestrator as a standalone MCP client. It only manages the queue (vet/verify/create/final report); it never spawns agents. |
| `swarm agent [--config agent.toml] [--name NAME] [--workdir DIR] [--log-file PATH]` | Launch an agent harness client (one task at a time). |
| `swarm status [--daemon-config swarm.toml]` | Show queue, run status, budget. |
| `swarm budget [--daemon-config swarm.toml]` | Show token and cost usage. |
| `swarm agents [--daemon-config swarm.toml]` | List registered agent harnesses. |
| `swarm publish [--daemon-config swarm.toml]` | Build the final report from verified tasks and mark the run answered (manual override). |
| `swarm end [--reason ...] [--daemon-config swarm.toml]` | End the swarm. |

- **Environment overrides:** `SWARM_CONFIG` overrides `--config` / `--daemon-config` (default `swarm.toml`); `SWARM_AGENT_CONFIG` overrides `--config` for `swarm agent` (default `agent.toml`).
- **Per-process log files:** each process writes to its own log by default (`daemon.log`, `orchestrator.log`, and `agent-<name>-<uid8>.log` in the agent's working directory), or to `--log-file PATH` when specified. Terminal status lines (`console()`) are written to both `stderr` and the active process log file.

`problem.toml` is a per-run question file:

```toml
question = "Is GNN the right tool for tabular data?"
```

## Dashboard

Served by the daemon on `[dashboard] host:port` (`http://127.0.0.1:8080`).
- `/` — Queue: filter by state, sort by state/agent type/priority/ID (asc/desc), inspect blocking parent tasks (`Blocked by` column) and retry counts (`Requeues` column), change priority, add tasks (→ `proposed`), and end individual tasks. The sidebar **Queue summary** cells are clickable links that filter the queue (e.g. click **Verified** to show only verified tasks; **Ready**/**Blocked** split `queued` by whether dependencies are satisfied; **All** clears the filter). A `queued` task whose dependencies aren't satisfied yet shows as **(blocked)** (or **(never runs)** if a dependency is permanently dead).
- `/task/{id}` — drill-down page (see *Drilling into a task* below).
- `/agents` — registered agent harnesses, their status (`working` / `idle`), current task type, PID, host, working directory, UID, and creation timestamp.
- `/orchestrator` — orchestrator liveness (`active` vs `stuck` based on `orchestrator_stale_seconds`), current action, last heartbeat age, PID/host/UID/workdir, and a live-updating activity log (`/orchestrator/api`).
- `/run` — current question, run status, start timestamp, link to view the final report, and controls to force **Publish report** or **End run**.
- `/usage` — global token/cost totals, **By model** token/cost breakdown, and **By task** token/cost breakdown.
- `/report` — full rendered final report.
- `/health` — JSON health check (`{"ok": true}`).
- When every active task is verified/terminal the orchestrator asks the completion judge once, then auto-publishes the final report (so it can't spin in "more work needed"). A human can force it via **`swarm publish`** or the **Publish report** button on `/run`.
- **End** buttons let you remove individual tasks (on `/`) or end the whole swarm (via **End run** on `/run`).

## MCP interface (daemon = server, Streamable HTTP at `[mcp] host:port/mcp`)

Tools, grouped by the actor that uses them (any MCP client can call any tool):

- **Agent harness**: `claim_task`, `renew_lease`, `release_task`, `submit_result`,
  `mark_failed`, `report_usage`, `report_activity`, `report_transcript`, `save_artefact`,
  `search_context`, `register_agent`, `propose_task`.
- **Orchestrator internals**: `approve_task`, `reject_task`, `verify_task`, `mark_incomplete`,
  `fail_task`, `requeue_task`, `requeue_running_tasks`, `mark_final_retry`, `create_task`,
  `get_dependents`, `add_dependencies`, `replace_dependencies`, `set_children_generated`,
  `add_verdict`, `orchestrator_heartbeat`, `publish_report`, `finalize_report`, `end_swarm`.
- **Dashboard / general**: `propose_task`, `set_priority`, `edit_task_description`,
  `start_run`, `end_swarm`, `search_context`, `get_task_detail`.

Resources: `swarm://tasks`, `swarm://agents`, `swarm://orchestrator`, `swarm://run`,
`swarm://usage`. Any MCP-compatible client can connect; a Python harness is shipped in
`src/swarm/client.py`.

## Drilling into a task & viewing artefacts (dashboard)

Open the queue page and click any task title to open **`/task/{id}`**:

- **Activity** — a live timeline (via Server-Sent Events at `/task/{id}/stream?kind=activity`) of what the agent and orchestrator are doing right now: `claim` → `search` → `llm_start`/`llm_done` → `tool` → `exec` → `result`, plus orchestrator verification stages (`verify_start`, `verify_done`, `verify`, `report`).
- **Raw transcript** — the LLM's actual streamed token output for that task (via `/task/{id}/stream?kind=transcript`), updated live.
- **Usage** — per-task token (`in`/`out`) and USD cost breakdown by model.
- **Artefacts** — files the agent produced (after completion or partial release) under `artefacts/task-<id>/`:
  `result.md`, `partial_result.md`, any `main.py`, `exec_stdout.txt`, `exec_stderr.txt`. Listed with inline view and download links.
- **Review history** — the orchestrator's verdicts (`verified`, `requeued`, `failed`,
  `incomplete`, `final retry`) with timestamps and reasons.

Set `artefacts_path` in `swarm.toml` (the per-task directory root) and
`stream_transcript` in `agent.toml` (default `true`) to capture the raw transcript.

Task states: `completed` means the **agent** finished the work; `verified` means the
**orchestrator** reviewed it. The orchestrator logs its decisions (vet/verify/requeue/
follow-up) to each task's live activity, so the drill-down shows the full lifecycle. Tasks
sitting too long in `completed` are flagged **"awaiting verification"** on the dashboard.
When the orchestrator judges a completed task `INCORRECT` or `INCOMPLETE` below `max_requeues`,
it requeues the same task with a clarified description carrying the judge's reason (on `INCOMPLETE`,
the prior partial output is preserved in `resume_context` so the next agent continues from it; on
`INCORRECT`, `resume_context` is cleared so the next attempt starts fresh). Once a task
hits `max_requeues`, the orchestrator marks the original task `failed` (terminal), spawns
numbered replacement/rewrite sub-task(s) (`<id>.01 <title>`, bounded by `max_followup_depth`),
and re-wires any dependent tasks onto the replacements. `incomplete` itself is only ever a
short-lived marker used *while* a task waits to be requeued or replaced — a task is not left
resting in `incomplete`.

## Crash resilience

Tasks are held by an agent under a **lease** (`lease_ttl_seconds` in `swarm.toml`, default
240s). The agent **renews the lease from a background thread** while it works, so a task is
only ever freed if the agent actually stops heartbeating.

- **Graceful close / error:** the agent saves its unfinished work as a `partial_result.md`
  artefact and **releases the task back to `queued`** (its lease cleared), so another agent
  can pick it up.
- **Hard crash (SIGKILL / power loss):** the lease lapses while the task is still `running`.
  The next `swarm agent` that starts **adopts** it (claiming the expired-lease `running`
  task), resumes from the saved `partial_result.md`/transcript/artefacts, and continues.
- A new agent that adopts a recovered task prints `recovered #N ... resuming prior work` and
  seeds the prior agent's work into its prompt.
- **Persistent process identities:** `swarm agent` persists its UUID in `<workdir>/.swarm_agent_id`
  and `swarm orchestrator` persists its UUID in `.swarm_orchestrator_id`, so restarting either
  process in the same directory reuses its identity instead of leaving duplicate registrations.
- **Orchestrator & daemon startup sweeps:** on startup, the orchestrator resets only orphaned
  `running` tasks whose lease is missing or expired (preserving tasks held by a live agent lease).
  When the daemon starts against an existing database, it automatically fails non-terminal tasks
  whose `requeue_count > max_requeues`, returns any lingering `incomplete` tasks to `queued`,
  requeues transient `failed` tasks that have no follow-ups and are still below `max_requeues`,
  and cascade-fails `queued` tasks whose parent dependencies are permanently unsatisfiable.

## Agent tools

Agents call tools through a native LLM `tool_calls` loop: the model may invoke a tool
mid-task and the harness feeds the result back before continuing. Each `[[agent_types]]`
block picks which tools it can use via its `tools = [...]` list, and the `[tools.<name>]`
section in `agent.toml` defines them. `search_context` (semantic search over prior results)
is always available to every agent.

Two kinds of tool definitions:

- **Built-in** — `type = "builtin"` (the default). The schema and implementation live in
  code (`src/swarm/tools/`). Built-ins: `arxiv_search` (arXiv API), `web_search`
  (DuckDuckGo with Bing fallback), `read` / `write` (task-workdir-scoped files), `execute` (Podman container).
- **Config-driven HTTP** — `type = "http"` lets you add a repository/search endpoint
  without touching code. The tool sends the request (`in = "query"|"path"|"header"`, plus optional static `headers`) and returns the response text (capped at 2 MiB raw read, truncated to 12 KB for the model).

```toml
[tools.arxiv_search]
type = "builtin"          # schema + impl from src/swarm/tools

[tools.crossref_search]
type = "http"             # any query/path/header endpoint
description = "Search CrossRef for scholarly works."
url = "https://api.crossref.org/works"
headers = { Accept = "application/json" }
params = [
  { name = "query", in = "query", required = true },
  { name = "rows",  in = "query", default = 5 },
]

[[agent_types]]
id = "research"
name = "Research"
description = "Web research: gathers and summarizes information from the web."
system_prompt = "You are a research agent that finds and summarizes accurate information."
tools = ["web_search", "arxiv_search", "read", "write"]   # plus crossref_search if listed here
```

`params[].in` is `query` (appended to the URL), `path` (URL-encoded and substituted into `{name}` in the URL),
or `header` (sent as an HTTP request header). Tool results (up to 12 KB) are fed back
into the conversation and recorded on the task's activity timeline as `tool` events. A
runaway model that keeps calling tools is capped after `max(3, max_loop_iterations*3)`
tool turns.

## Configuration

- `swarm.toml` — LLM + embeddings, SQLite path (`sqlite_path`), vector-store path (`vector_db.path`), artefacts path (`artefacts_path`), Podman
  images/flags (`[podman]`), budgets (`[budget]`), pricing table (`[pricing.<model>]`), orchestrator agent max, `lease_ttl_seconds` (task
  lease timeout, default 240s), decomposition knobs (`max_decomposition_tasks` default 60,
  `max_decomposition_per_call` default 15, `max_decomposition_depth` default 10), `max_followup_depth` (follow-up
  chain cap), `max_requeues` (retry cap per task), `orchestrator_stale_seconds`, logging/audit (`[logging]`),
  dashboard (`[dashboard]`) + MCP (`[mcp]`) endpoints.
- `agent.toml` — agent LLM settings (`[llm]`), `max_loop_iterations`, `stream_transcript` (default
  `true`), `workdir` (optional explicit run/identity directory), `daemon_endpoint` (default `"http://127.0.0.1:8000/mcp"`), optional
  `[podman]` and `[pricing.<model>]` overrides, `[logging]`, the `[tools.<name>]` tool definitions, and `[[agent_types]]` definitions
  (`research`, `code`, `planner`, `reviewer`, `synthesis`, `extraction`, `editor`).

> Note: root-level scalar keys in both files must appear **above** any `[section]` headers
> (standard TOML table scoping).

## Costs & budgets

- Every LLM request (in both the orchestrator and agents, via `UsageReporter`) reports token usage and cost to the daemon, updating global, per-model, and per-task counters persisted in SQLite (`counters` and `task_usage` tables).
- Cost is taken from the API response when provided; otherwise it is estimated from the `[pricing]`
  table in config (USD per 1M input/output tokens), falling back to built-in default pricing (`gpt-4o-mini`, `deepseek/deepseek-flash`, or `"*"` wildcard).
- `[budget] max_tokens` / `max_money` are global caps; hitting either cap automatically marks the run `budget_exhausted` and stops further work.

## Containerization

Any code the LLM produces is executed inside a **Podman** container (never on the host) via
`src/swarm/podman_runner.py`. Images (keyed by agent type with a `default` fallback) and extra `run_flags` are configured in `[podman]` in `swarm.toml` or `agent.toml`.

## Running the tests

```bash
pytest
```

## Layout

```
src/swarm/
  config.py         TOML loaders + dataclass models
  logging.py        app logger + console tee + JSON audit log
  llm.py            LLM/embedding clients + Budget (tokens/cost/caps)
  store/db.py       SQLite schema + task state machine + dependencies + agents + usage
  store/vectors.py  ChromaDB semantic search
  mcp_server.py     MCP tools + resources
  client.py         Python MCP client wrapper (async + sync helpers + UsageReporter)
  agents.py         agent-type definitions + LLM tool schemas
  agent_loop.py     agent harness (claim → search → tool-call loop → submit)
  tools/            agent tool registry + implementations (arxiv, web_search,
                    http, read/write, execute)
  podman_runner.py  containerized code execution
  orchestrator.py   vet/verify/decompose/expand/complete loop + final report
  daemon.py         process wiring + startup recovery sweep (MCP server + dashboard)
  dashboard/app.py  FastAPI dashboard
  cli.py            `swarm` (daemon/orchestrator/agent/status/budget/agents/publish/end)
  prompts/          curated LLM system prompts (agent.py, orchestrator.py)
```