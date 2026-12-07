# Erebor Daemon (`erebor daemon`)

The **Erebor Daemon** is the central, long-running control-plane server for an Erebor research run. It owns all persistent state (SQLite task DAG, Research Knowledge Graph, ChromaDB verified vector memory, token/cost budget counters, and on-disk task artefacts) and exposes two HTTP interfaces in one process:

1. **Streamable HTTP MCP Server** (`http://127.0.0.1:8000/mcp`) — used by the independent orchestrator, worker agents, and CLI monitoring commands.
2. **FastAPI Web Dashboard** (`http://127.0.0.1:8080`) — real-time monitoring, task inspection, verified memory & Knowledge Graph exploration, analytics, and paper generation.

The daemon is strictly **server-only**: it never spawns orchestrator or worker processes and never runs LLM-generated code on the host.

---

## Architecture

```mermaid
flowchart TB
    subgraph Daemon["erebor daemon (Single Process)"]
        direction TB
        DB[(SQLite WAL<br/>erebor.db<br/>Tasks · DAG · Usage · KG)]
        VS[(ChromaDB<br/>vector_store<br/>Verified Chunks)]
        FS[(Artefacts Dir<br/>artefacts/task-id/)]
        BUD[Budget & Pricing<br/>Persistent Counters]
        AUD[JSONL Audit Log<br/>audit.jsonl]
        MCP["MCP Streamable HTTP<br/>:8000/mcp"]
        UI["FastAPI Dashboard<br/>:8080"]
        KG[KG Extractor<br/>store/kg.py]
        PAP[Paper Author<br/>paper.py]

        MCP --- DB
        MCP --- VS
        MCP --- BUD
        MCP --- KG
        MCP --- PAP
        UI --- DB
        UI --- VS
        UI --- BUD
        UI --- PAP
        DB --- AUD
        DB --- FS
    end

    Orch["erebor orchestrator"] <-->|MCP HTTP| MCP
    Workers["erebor agent -n N"] <-->|MCP HTTP| MCP
    CLI["erebor status/budget/paper/end"] <-->|MCP HTTP| MCP
    Browser["User Browser"] <-->|HTTP / SSE| UI
```

**Source modules:** `src/erebor/daemon.py`, `src/erebor/mcp_server.py`, `src/erebor/store/db.py`, `src/erebor/store/vectors.py`, `src/erebor/store/kg.py`, `src/erebor/dashboard/app.py`, `src/erebor/paper.py`, `src/erebor/llm.py`, `src/erebor/logging.py`.

---

## Recommended Run Directory Layout

Erebor resolves runtime state paths (`sqlite_path`, `artefacts_path`, `[vector_db].path`, and log files) **relative to each process's current working directory (`cwd`)**. Organize each research run into four dedicated folders so database files, logs, and worker identities stay cleanly separated:

```text
my_run/
├── configs/
│   ├── erebor.toml          # Daemon config (DB, vector store, budget, pricing, Podman, paper LLM)
│   ├── orchestrator.toml    # Orchestrator config (planning/verification LLM, [prompts], [skills], [tools.*], [[agent_types]])
│   ├── agent.toml           # Worker config (per-difficulty LLMs, loop/role filters)
│   └── problem.toml         # Research question (`question = "..."`)
├── queue/                   # Launch `erebor daemon` from here (owns erebor.db, vector_store/, artefacts/, daemon.log)
└── agents/
    ├── orchestrator/        # Launch `erebor orchestrator` from here (owns orchestrator.log, .erebor_orchestrator_id)
    └── workers/             # Launch `erebor agent -n N` from here (owns agent-1..N/, worker logs)
```

---

## Starting & Controlling the Daemon

```bash
# Always launch from the run's queue/ directory so DB, vector_store, artefacts, and daemon.log stay together
cd my_run/queue
erebor daemon --config ../configs/erebor.toml --problem ../configs/problem.toml

# Override log file path
erebor daemon --config ../configs/erebor.toml --problem ../configs/problem.toml --log-file /path/to/daemon.log
```

### CLI Options & Environment Variables

| Option / Env | Default | Purpose |
| --- | --- | --- |
| `--config PATH` | `$EREBOR_CONFIG` or `erebor.toml` | Path to daemon TOML configuration |
| `--problem PATH` | *(required)* | `problem.toml` with a root-level non-empty `question = "..."` string. `erebor daemon` validates the file before starting and exits with a clear error if missing or malformed (ignored if a run is already `running`). |
| `--log-file PATH` | `[logging].file` or `daemon.log` | Per-process log file (resolved relative to `cwd`) |

### Monitoring & Control CLI Subcommands

All control commands connect to the daemon's MCP endpoint (derived from `--daemon-config`, default `$EREBOR_CONFIG` / `erebor.toml`):

| Command | Action |
| --- | --- |
| `erebor status` | Prints run status, token/USD usage, state/difficulty breakdown, and task list |
| `erebor budget` | Prints global and per-model token counts and USD spend |
| `erebor agents` | Lists registered orchestrator and worker harnesses with status and workdirs |
| `erebor publish` | Builds the final Markdown report from all `verified` tasks and marks the run `answered` |
| `erebor paper` | Runs the 4-stage agentic paper author (`src/erebor/paper/`) and writes both SQLite and `<artefacts_path>/paper.md` |
| `erebor end [--reason TEXT]` | Marks the active run `ended` (or `budget_exhausted`) |

### Safely Stopping, Upgrading & Resuming a Run

1. **Stop workers first** (`Ctrl-C` once): each worker finishes or cleanly releases its active task back to `queued` with `partial_result.md` saved.
2. **Stop the orchestrator, then the daemon** (`Ctrl-C`). SQLite WAL (`erebor.db`) and ChromaDB (`vector_store/`) preserve all state.
3. **Upgrade code or configs** (e.g. `pip install .`, update `orchestrator.toml`, or edit `prompts/` / `skills/`).
4. **Restart in order:**
   - Start `erebor daemon --config ../configs/erebor.toml --problem ../configs/problem.toml` from `queue/` (when the run is already `running`, `--problem` is validated and skipped without resetting state).
   - Start `erebor orchestrator` (re-publishes updated `[[agent_types]]`, `[prompts]`, `[skills]`, and `[tools.*]`; by default only reclaims **expired** `running` leases — pass `--reset-running` if you want to immediately reset all `running` tasks back to `queued`).
   - Start `erebor agent -n N` (workers inherit the latest synced config automatically).

---

## Configuration (`erebor.toml`)

Sample file: [`configs/erebor.toml`](../configs/erebor.toml).

> **Important TOML & Path Rules**
> - Root-level scalar keys (`sqlite_path`, `artefacts_path`, `lease_ttl_seconds`, `max_requeues`, etc.) **must appear above** any `[section]` headers.
> - Runtime paths (`sqlite_path`, `artefacts_path`, `[vector_db].path`, `[logging].file`, `[logging].audit_path`) resolve **relative to the daemon's current working directory (`cwd`)**, not the directory containing `erebor.toml`. Launch `erebor daemon` from your run's queue directory so all state stays together.

### Root Keys

| Key | Default | Description |
| --- | --- | --- |
| `sqlite_path` | `"erebor.db"` | SQLite WAL database file |
| `artefacts_path` | `"artefacts"` | Root directory for per-task artefacts (`artefacts/task-<id>/`) |
| `lease_ttl_seconds` | `240.0` | Seconds before an unrenewed `running` task lease expires and becomes reclaimable |
| `orchestrator_stale_seconds` | `60.0` | Seconds since last orchestrator heartbeat before `/orchestrator` flags it `stuck` |
| `max_requeues` | `3` | Maximum retries per task before giving up (`0` = unlimited). Inherited automatically by the orchestrator |

### Sections

- **`[vector_db]`** — `path` (`"./vector_store"`), `chunk_chars` (`1500`), `chunk_overlap` (`200`), `max_distance` (`0.75` cosine distance cutoff).
- **`[llm]`** — Used by the daemon for **KG extraction** on `verify_task` and **agentic paper generation** (`/paper` / `erebor paper`). Keys: `api_key`, `base_url`, `model`, `temperature`, `timeout`, `max_retries`, `max_input_tokens` (default `128000`; `0` = unlimited), `max_output_tokens` (default `8192`; `context_length = max_input_tokens + max_output_tokens`), `reasoning_effort`, `ca_file`.
- **`[embeddings]`** — OpenAI-compatible embeddings endpoint for ChromaDB (`api_key`, `base_url`, `model_name`, `timeout`). If `api_key` is empty, it automatically falls back to `[llm].api_key` (if both are empty, semantic indexing/search is disabled).
- **`[podman]` & `[podman.images]`** — Authoritative container execution settings (`timeout`, `run_flags`, `images.default`, `images.code`, `images.research`). Automatically synced to worker agents on `register_agent` (local `agent.toml` overrides win).
- **`[budget]`** — Global caps: `max_tokens` (`0` = unlimited) and `max_money` in USD (`0.0` = unlimited). Reaching either cap sets run status to `budget_exhausted`.
- **`[pricing."<model>"]`** — Per-model fallback pricing in USD per 1M tokens (`input`, `output`), used when an API does not return `total_cost`. Synced automatically to both the orchestrator and worker agents on `register_agent`.
- **`[logging]`** — `file` (`"daemon.log"`), `level` (`"INFO"`), `audit_path` (`"audit.jsonl"`).
- **`[dashboard]`** — `host` (`"127.0.0.1"`), `port` (`8080`). Set `host = "0.0.0.0"` to view the dashboard from another machine on your LAN/VPN.
- **`[mcp]`** — `host` (`"127.0.0.1"`), `port` (`8000`), and optional `api_key` (enforces `Authorization: Bearer` / `X-API-Key` on incoming MCP requests; falls back to `EREBOR_MCP_API_KEY`). Set `host = "0.0.0.0"` when running workers or the orchestrator on remote machines.

### Multi-Machine & Isolation Principles

- **One daemon per run (restartable):** Each research run owns its own isolated `my_run/queue/` (`erebor.db`, `vector_store/`, `artefacts/`) and a single daemon process. The daemon may be safely restarted mid-run — persistent counters, task states, embeddings, KG nodes, and startup crash recovery resume seamlessly.
- **Zero shared disk by design:** The daemon, orchestrator, and worker agents communicate strictly over HTTP MCP with **no shared filesystem required** between machines.
  - Bind `[mcp].host = "0.0.0.0"` in `erebor.toml` and point remote workers/orchestrators at `daemon_endpoint = "http://<daemon-host>:8000/mcp"`.
  - Workers stage prior and parent task artefacts locally over MCP (`get_artefact`) and upload newly created/modified text or binary artefacts back to the daemon (`save_artefact`), so remote `code` and `planner` workers run Podman with `/work/parents/task-<pid>` without any shared disk.
- **Authentication:** Set `[mcp].api_key` in `erebor.toml` (or `EREBOR_MCP_API_KEY`) to require `Authorization: Bearer <key>` or `X-API-Key: <key>` on `/mcp` (matching `daemon_api_key` in `orchestrator.toml` / `agent.toml`). The web dashboard on `:8080` does not have built-in authentication, so bind `0.0.0.0` only on a private LAN, VPN, or Tailscale tailnet.
- **Single daemon `[llm]`:** One `[llm]` block in `erebor.toml` powers both Knowledge Graph extraction on `verify_task` and agentic paper generation (`/paper`, which queries `query_graph` alongside `search_context` for consistent notation, theorem statements, and citations).

---

## Persistent State & Storage

### 1. SQLite State Machine (`src/erebor/store/db.py`)

Opened with `PRAGMA journal_mode=WAL` and `PRAGMA foreign_keys=ON` behind a re-entrant lock (`threading.RLock`). Schema migrations run automatically on startup.

**Core tables:**
- `tasks` — Task metadata, `state`, `difficulty` (`easy|medium|hard`), `priority`, `result`, `lease_owner`, `lease_until`, `requeue_count`, `resume_context`, `followup_of`, `followup_depth`, `children_generated`.
- `task_dependencies` — Directed DAG edges `(task_id, depends_on)`.
- `task_activity` — Timestamped stage log (`claim`, `search`, `tool`, `exec`, `llm_start`, `llm_done`, `nudge`, `retry`, `verify_start`, `verify_done`, `verify`, `result`, `error`, `released`).
- `task_transcript` — Raw streamed LLM token deltas.
- `task_verdicts` — Orchestrator review history (`verified`, `requeued`, `failed`) with judge notes.
- `artefacts` — Registered files stored under `artefacts/task-<id>/` (`result.md`, `partial_result.md`, `main.py`, `last_execute.log`, plots, etc.).
- `agents` — Registered worker harnesses and orchestrator (`uid` unique key, `name`, `agent_type`, `status`, `pid`, `workdir`, `hostname`, `last_seen`, `status_message`).
- `orchestrator_activity` — Rolling 500-line orchestrator liveness & action log.
- `run_state` — Key-value store for `question`, `status` (`idle|running|paused|answered|ended|budget_exhausted`), `final_report`, `final_paper`, `started_at`, and published `agent_types`.
- `counters` & `task_usage` — Persistent global, per-model, and per-task token/cost accounting (survives daemon restarts).
- `embeddings` — Tracks ChromaDB IDs per verified task.
- `kg_nodes` & `kg_edges` — Typed Research Knowledge Graph (`Symbol`, `Theorem`, `Algorithm`, `Assumption`, `Experiment`, `Citation` and relations `DEFINES`, `USES_SYMBOL`, `ASSUMES`, `PROVES`, `IMPLEMENTS`, `BENCHMARKS`, `CITES`, `CONTRADICTS`).

**Task State Transitions (`VALID_TRANSITIONS`):**
```text
proposed ──▶ queued ──▶ running ──▶ completed ──▶ verified  (indexed in ChromaDB + KG)
   │           ▲  │        │            │             │
   │           │  │        ├──▶ failed  ├──▶ queued (orchestrator/dashboard requeue)
   │           │  │        │            └──▶ failed (exhausted max_requeues / superseded)
   ▼           │  ▼        ▼            ▼             ▼
removed ◀──────┴──┴────────┴────────────┴─────────────┘ (any state can transition to removed;
                                                         dashboard Requeue returns completed/failed/verified/removed to queued)
```

- **Terminal states for dependency satisfaction:** `verified`, `removed`, `failed`. A queued task is **ready** only when all `depends_on` parents are `verified` (tasks blocked behind a `failed`/`removed` parent are flagged `unsatisfiable` / `never runs`).
- **Audit log (`audit.jsonl`):** Every task state transition is appended as a JSONL record `{ts, actor, task_id, from, to, detail}`.
- See the **[Task Queue & Scheduling Guide](queue.md)** for full details on priority claiming, worker specialization filters, lease TTL/renewal, soft-pause lifecycle, and requeue/escalation semantics.

### 2. Verified-Only Semantic Memory (`src/erebor/store/vectors.py`)

- Embedded `chromadb.PersistentClient` (`task_context` collection, cosine distance).
- **Verified-only discipline:** Tasks are chunked (`chunk_chars=1500`, `chunk_overlap=200`, paragraph/line-aligned) and upserted **only** when `verify_task` succeeds.
- If a task is later requeued or failed (`requeue_task`, `fail_task`, or dashboard **Requeue**), its chunks are deleted from ChromaDB so stale/incorrect drafts never pollute `search_context`.

### 3. Verified-Only Research Knowledge Graph (`src/erebor/store/kg.py`)

- On `verify_task`, the daemon runs a single `temperature=0.0` structured JSON extraction call via `self.llm` (falling back to deterministic `arXiv:` citation extraction if offline) to extract up to 12 canonical entities and 15 typed edges and upsert them into `kg_nodes` / `kg_edges`.
- Extraction failures are logged and **never block** task verification.
- `query_graph` uses ranked OR-matching across query tokens (weighting entity name matches higher than summaries), and node upserts preserve the original defining `source_task_id`.
- On `requeue_task`, `fail_task`, or dashboard **Requeue**, task-sourced KG edges and orphaned nodes are cleaned up via `delete_kg_for_task`.

---

## Startup Crash Recovery (`Daemon._sweep_over_requeued`)

Before opening the MCP server and dashboard, the daemon runs a deterministic recovery sweep:

1. **Give up over-cap tasks:** Marks any non-terminal task with `requeue_count > max_requeues` as `failed`.
2. **Reclaim expired `running` leases:** Moves only `running` tasks whose lease has expired back to `queued` (leaving live workers undisturbed).
3. **Recover blocked tasks:** Requeues transiently-failed tasks under `max_requeues` and cascade-fails queued tasks permanently blocked behind dead parents so the DAG never deadlocks.

---

## MCP Interface (`http://<host>:<port>/mcp`)

### Resources

| URI | Description |
| --- | --- |
| `erebor://tasks` | Lean JSON list of all tasks (omits heavy `result`/`resume_context` bodies to stay well under MCP SSE limits; includes `dependencies`, `ready`, `unsatisfiable`, `followups`) |
| `erebor://agents` | All registered agents with derived live status (`working` while holding an unexpired lease, else `idle`) |
| `erebor://orchestrator` | Orchestrator liveness status (`active`/`stale`) and recent activity |
| `erebor://run` | Run status, question, `started_at`, and report/paper availability links |
| `erebor://paper` | Full generated research paper Markdown |
| `erebor://usage` | Global and per-model token counts and USD spend |
| `erebor://kg` | Verified Research Knowledge Graph nodes, 1-hop edges, and stats |

### Tools

- **Worker Tools:** `claim_task`, `renew_lease`, `release_task`, `submit_result`, `mark_failed`, `report_usage`, `report_activity`, `report_transcript`, `save_artefact`, `search_context`, `query_graph`, `register_agent`, `propose_task`.
- **Orchestrator Tools:** `set_agent_types`, `approve_task`, `reject_task`, `verify_task`, `fail_task`, `requeue_task`, `requeue_running_tasks`, `set_run_steering`, `create_task`, `get_dependents`, `add_dependencies`, `replace_dependencies`, `set_children_generated`, `add_verdict`, `orchestrator_heartbeat`, `publish_report`, `finalize_report`, `create_paper`, `end_erebor`.
- **General / Inspection Tools:** `get_task_detail` (full task body + latest `last_execute.log` / `exec_stdout.txt`), `set_priority`, `edit_task_description`, `start_run`.

---

## FastAPI Web Dashboard (`http://<host>:<port>`)

| Route | Purpose |
| --- | --- |
| `/` | **Queue:** Run progress banner (with **Awaiting Steering** controls), right-hand **Controls** panel (**Start**, soft-**Pause**, **Stop**, **Publish Report**), clickable state/difficulty sidebar with hover definitions, search (`#id`/title/desc), state/agent/difficulty/sort filters, `+ Propose Task` drawer, and task table with `Blocked by` links (`/run` redirects here) |
| `/dag` | **DAG Visualizer:** Interactive layered `<canvas>` view of the task dependency graph (depth from roots, state-colored nodes, directed `depends_on` edges, pan/zoom/fit, and click-to-inspect sidebar backed by `/dag/api`) |
| `/task/{id}` | **Task Drill-Down:** Full metadata, collapsible **Manage Task** drawer (priority, description, **Requeue Task**, End), Result with copy button, per-task Usage, live SSE **Activity** & **Raw transcript** streams (`/task/{id}/stream`), Review history, and Artefacts viewer/downloader |
| `/agents` | **Agents:** KPI summary strip (`Total`, `Working`, `Idle`, `Active Leases`), `All`/`Working`/`Idle` filter, and live worker cards showing current task, elapsed time, lease countdown, model/token/cost, latest activity step + mini-feed, or last completed task |
| `/orchestrator` | **Orchestrator:** Liveness status (`active`/`stuck`), heartbeat age, current action, and live polling activity log (`/orchestrator/api`) |
| `/memory` | **Verified Memory Explorer:** Two tabs — **Semantic Search** (live ChromaDB queries with similarity % bars, cosine distance, agent/cutoff filters, keyword highlights, and `/memory/api`) and **Knowledge Graph** (interactive force-directed `<canvas>` plot with drag/pan/zoom, hover neighborhood isolation, kind toggles, live Node Inspector, entity cards, `/memory/kg/api`, and `/memory/kg/graph`) |
| `/report`, `/paper` | **Report & Paper:** Unified **Report** nav tab with **Final Report** (`/report`) and **Research Paper** (`/paper`) sub-tabs, rendered Markdown views, downloads (`/report/download`, `/paper/download`), and live background agentic paper generation (`/create-paper`, `/paper/api`) |
| `/analytics` | **Analytics & Usage:** Unified spend and diagnostics page (`/usage` redirects here) — token/USD KPI cards with `[budget]` cap gauges, SVG **Cost Share by Model**, **Task State Distribution**, and **Cost by Agent Type** donuts, `By model` / `By task` tables, verification pass & 1st-pass rates, throughput/duration, difficulty mix bar, slow/stuck task detector, and recent retries/issues |
| `/health` | JSON health check (`{"ok": true}`) |

---

## Troubleshooting

- **DB created in the wrong folder:** Remember `sqlite_path`, `artefacts_path`, and `vector_db.path` resolve relative to `cwd`. Always `cd` into your run's queue directory before running `erebor daemon --config ../configs/erebor.toml`.
- **ChromaDB search returns 0 hits:** Check `[embeddings].api_key` in `erebor.toml` and verify tasks have reached `verified` (unverified tasks are never embedded). Use `/memory` with `Max dist = All (<= 2.00)` to inspect raw cosine distances.
- **Knowledge Graph empty:** Ensure `[llm].api_key` is set in `erebor.toml` (otherwise only deterministic `arXiv:` citations are extracted) and check `daemon.log` for `verify_task: kg indexed`.
- **Run halted with `budget_exhausted`:** Inspect `erebor budget` or `/analytics`; raise `[budget].max_tokens` / `max_money` in `erebor.toml` and restart if you want to continue.
