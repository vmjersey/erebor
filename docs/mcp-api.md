# MCP Protocol Reference (`http://<host>:<port>/mcp`)

The Erebor daemon exposes a **Streamable HTTP MCP** server (`src/erebor/mcp_server.py`). The orchestrator, worker agents, CLI commands, and any custom external MCP client interact with the daemon exclusively through the resources and tools below.

All tool responses are JSON-encoded strings.

---

## Authentication (Optional API Key)

The MCP endpoint accepts optional API-key authentication. When unset/empty, the server remains open for local development.

1. **Generate a random API key (Linux):**
   ```bash
   # URL-safe base64 (256-bit, recommended)
   openssl rand -base64 32 | tr -d '=+/' | head -c 43; echo

   # Or 64-char hex
   openssl rand -hex 32

   # Or with Python (prefixed)
   python3 -c 'import secrets; print("erb_" + secrets.token_urlsafe(32))'
   ```
2. **Enable on the daemon** (`erebor.toml` under `[mcp]`, or via `EREBOR_MCP_API_KEY`):
   ```toml
   [mcp]
   host = "127.0.0.1"
   port = 8000
   api_key = "your-generated-key"
   ```
3. **Configure Erebor clients** (`orchestrator.toml` and `agent.toml`, above any `[section]` header, or via `EREBOR_MCP_API_KEY`):
   ```toml
   daemon_endpoint = "http://127.0.0.1:8000/mcp"
   daemon_api_key = "your-generated-key"
   ```
   CLI control commands (`erebor status`, `budget`, `agents`, `publish`, `paper`, `end`) automatically send `[mcp].api_key` from `erebor.toml` (or `EREBOR_MCP_API_KEY`).
4. **Custom external MCP clients** must send either header on every HTTP request (otherwise the server responds `401 Unauthorized` with `WWW-Authenticate: Bearer`):
   - `Authorization: Bearer <api_key>`
   - `X-API-Key: <api_key>`

---

## Resources

| URI | MIME Type | Description |
| --- | --- | --- |
| `erebor://tasks` | `application/json` | Lean list of all tasks (omits heavy `result`/`resume_context` bodies and caps `title`/`description` to stay well under MCP SSE limits; includes `dependencies`, `ready`, `unsatisfiable`, `followups`, `dag_depth`, `has_result`). |
| `erebor://agents` | `application/json` | All registered worker harnesses and the orchestrator with derived live status (`working` while holding an unexpired lease, else `idle`), `pid`, `uid`, `workdir`, `hostname`, `last_seen`, `status_message`. |
| `erebor://orchestrator` | `application/json` | Orchestrator liveness object (`agent`: `active`/`stale`/`stopped`, heartbeat age) and rolling `activity` log. |
| `erebor://run` | `application/json` | Run state: `status`, `question`, `started_at`, `report_link`, `has_report`, `paper_link`, `has_paper`, `awaiting_steering`, `expand_request`, `steering_direction`, `auto_paused`, `pause_reason`. |
| `erebor://paper` | `text/markdown` | Full generated research paper Markdown (empty string if not yet generated). |
| `erebor://kg` | `application/json` | Verified Research Knowledge Graph (`stats`, `count`, `nodes` with 1-hop `outgoing`/`incoming` edges, up to 100 nodes). |
| `erebor://usage` | `application/json` | Global & per-model usage: `tokens_in`, `tokens_out`, `cost`, `max_tokens`, `max_money`, `exhausted`, `by_model`. |

---

## Tools

### Worker & Execution Tools

| Tool | Parameters | Description |
| --- | --- | --- |
| `register_agent` | `name`, `agent_type`, `workdir=""`, `hostname=""`, `agent_uid=""`, `pid=None` | Registers (or reconnects by `agent_uid`/`workdir`) a worker or orchestrator. Returns `agent` plus synced `podman`, `max_requeues`, `budget`, `pricing`, and `agent_types`. |
| `claim_task` | `agent_id=None`, `allowed_types=None`, `allowed_difficulties=None` | Claims the highest-priority dependency-ready `queued` task (or expired-lease `running` task). Returns `task`, `lease_ttl`, `parent_results`, `parent_artefacts`, `prior_artefacts`, `prior_activity`, `prior_transcript`, `resume_context`, and refreshed `agent_types`. |
| `renew_lease` | `task_id`, `agent_id` | Extends `lease_until` for the owning worker (`{"ok": bool}`). |
| `release_task` | `task_id`, `actor="agent"`, `partial_result=None` | Saves unfinished work to `partial_result.md` and returns a `running` task to `queued` with cleared lease. |
| `submit_result` | `task_id`, `result` | Stores `result` and transitions `running → completed`. Rejects if the task is no longer `running`. |
| `mark_failed` | `task_id`, `detail=""` | Transitions a `running` task to `failed`. |
| `report_usage` | `input_tokens`, `output_tokens`, `cost=None`, `model=""`, `task_id=None` | Records global, per-model, and optional per-task token/cost deltas. Computes cost from daemon `[pricing.*]` if `cost` is `None`/`0.0`. Transitions run to `budget_exhausted` when a cap is reached. |
| `report_activity` | `task_id`, `stage`, `message=""`, `detail=""` | Appends a timestamped stage event to `task_activity`. |
| `report_transcript` | `task_id`, `delta` | Appends a raw streamed LLM text delta to `task_transcript`. |
| `save_artefact` | `task_id`, `name`, `content`, `kind="text"`, `encoding="utf-8"` | Saves a text or `base64`-encoded binary file under `artefacts/task-<id>/<name>` (supports safe relative subpaths like `plots/fig1.png`). |
| `get_artefact` | `task_id`, `name` | Fetches an artefact (up to 2 MB, UTF-8 or base64) for zero-shared-disk staging. |

### Memory & Knowledge Graph Tools

| Tool | Parameters | Description |
| --- | --- | --- |
| `search_context` | `query`, `k=5`, `agent_type=""` | Semantic search over verified ChromaDB chunks. |
| `query_graph` | `query=""`, `kind=""`, `limit=15`, `src_kind=""`, `relation=""`, `dst_kind=""`, `hops=1` | Ranked OR-search over verified KG entities (`Symbol`, `Theorem`, `Algorithm`, `Assumption`, `Experiment`, `Citation`) with optional directional triple filtering (`src_kind --[relation]--> dst_kind`) and 1-hop or 2-hop (`hops=2`) typed relations. |
| `get_kg_bridges` | `limit=12` | Returns deterministic 2-hop cross-task KG bridges (shared symbols/assumptions spanning multiple tasks, contradiction propagation chains, and theory-vs-empirical coverage). |

### Orchestrator & Queue Management Tools

| Tool | Parameters | Description |
| --- | --- | --- |
| `set_agent_types` | `agent_types: list[dict]` | Publishes `[[agent_types]]` definitions (including resolved prompts, wired custom skills, and on-demand `available_skills`) to `run_state`. |
| `set_tool_configs` | `tools: dict[str, dict]` | Publishes `[tools.*]` definitions (`builtin`, `http`, `mcp`) to `run_state` so workers inherit them on `register_agent` and `claim_task`. |
| `orchestrator_heartbeat` | `uid`, `status`, `message`, `detail=""` | Updates orchestrator `last_seen` and appends deduplicated activity lines. |
| `create_task` | `title`, `description`, `required_agent_type=""`, `priority=0`, `followup_of=None`, `difficulty="medium"` | Creates a task directly in `queued` state. |
| `propose_task` | `title`, `description`, `required_agent_type=""`, `priority=0`, `created_by=""`, `difficulty="medium"` | Places a new task into `proposed` state for orchestrator vetting. |
| `approve_task` | `task_id` | Transitions `proposed → queued`. |
| `reject_task` | `task_id` | Permanently deletes a `proposed` task. |
| `verify_task` | `task_id` | Transitions `completed → verified`, chunks/upserts into ChromaDB, and extracts/ingests KG nodes & edges. |
| `fail_task` | `task_id` | Deletes ChromaDB/KG entries and transitions task to `failed`. |
| `requeue_task` | `task_id`, `clear_result=True`, `new_description=""`, `seed_resume=False`, `difficulty=""` | Clears ChromaDB/KG, optionally seeds `resume_context` or updates description/difficulty, transitions to `queued`, and increments `requeue_count`. |
| `requeue_running_tasks` | `force=False` | Reclaims expired `running` leases back to `queued` (`force=True` resets all `running` tasks). |
| `add_verdict` | `task_id`, `decision`, `note=""` | Appends a review verdict (`verified`, `requeued`, `failed`) to `task_verdicts`. |
| `get_dependents` | `task_id` | Returns list of child task IDs depending on `task_id`. |
| `add_dependencies` | `task_id`, `parent_ids: list[int]` | Adds `depends_on` edges for `task_id`. |
| `replace_dependencies` | `task_id`, `old_parent_ids: list[int]`, `new_parent_ids: list[int]` | Atomically re-wires a task's parent dependencies (used after failed-task rewrites). |
| `set_children_generated` | `task_id` | Marks a task as expanded (`children_generated = 1`). |
| `set_run_steering` | `awaiting_steering=False`, `consume_expand=0` | Sets `awaiting_steering` flag and optionally decrements human-requested `expand_request`. |
| `get_pending_orchestrator_messages` | `limit=10` | Returns pending human Q&A or direction-spawn messages submitted from `/orchestrator` (including `requested_count`). |
| `reply_orchestrator_message` | `message_id`, `response`, `status="answered"`, `tasks_created=None` | Records the orchestrator's reply and any newly created task IDs for a human message. |

### Run Control & Inspection Tools

| Tool | Parameters | Description |
| --- | --- | --- |
| `get_task_detail` | `task_id` | Returns full `task`, `activity`, `verdicts`, `transcript`, `artefacts`, and latest `execution_log` (`last_execute.log` / `exec_stdout.txt`). |
| `set_priority` | `task_id`, `priority` | Updates a task's numeric priority. |
| `edit_task_description` | `task_id`, `description` | Updates a task's description. |
| `start_run` | `question` | Sets the research question and marks run `running`. |
| `pause_run` | `reason=""`, `auto=False` | Soft-pauses a `running` run (`paused`), blocking new task claims while active tasks finish and recording `reason` in the audit log (`auto=True` marks an automatic LLM-error pause eligible for recovery auto-resume). |
| `resume_run` | `reason=""`, `auto_only=False` | Resumes a `paused` run (`running`). When `auto_only=True`, only resumes runs where `auto_paused=True` (never overrides a manual operator pause). |
| `publish_report` | `markdown` | Saves `final_report` and marks run `answered`. |
| `finalize_report` | *(none)* | Deterministically compiles `final_report` from all `verified` tasks and marks run `answered`. |
| `create_paper` | `max_turns=None` | Runs `generate_research_paper()` (falling back to verified tasks if no report is published yet, using `max_turns` or `[paper].max_turns`), saves `final_paper`, and appends a `paper_versions` row. |
| `end_erebor` | `reason="ended"` | Marks the run `ended` (or `budget_exhausted`). |

---

## Python Client Example

```python
import asyncio
from erebor.client import EreborClient, _loads

async def main():
    async with EreborClient("http://127.0.0.1:8000/mcp").connect() as c:
        run = _loads(await c.resource("erebor://run"))
        kg = _loads(await c.tool("query_graph", query="algorithm", limit=5))
        print(run, kg)

asyncio.run(main())
```
