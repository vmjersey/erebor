# Erebor Orchestrator (`erebor orchestrator`)

The **Erebor Orchestrator** acts as the **research lead** for an Erebor run — an independent MCP client process responsible for decomposing the research question, vetting proposed tasks, verifying completed deliverables, repairing failed branches, expanding promising directions, and publishing the final report. It **never spawns worker agent processes** — workers run independently via `erebor agent`.

### Research-Lead Philosophy & Operating Modes

- **Pragmatic research lead:** The orchestrator enforces mathematical and empirical rigor on core claims, proofs, and benchmarks (rejecting fabricated numbers, sign flips, or invalid proof steps), while accepting honest negative results, counterexamples, and corrected/restricted theorems rather than wasting retries on cosmetic polish.
- **Hands-off (autonomous) mode:** Arm `problem.toml`, set `[budget]` caps in `erebor.toml`, and let the orchestrator decompose, verify, rewrite, and publish `/report` end-to-end.
- **Active steering (human-in-the-loop) mode:** Researchers can intervene mid-run via the web dashboard without stopping the swarm — use `+ Propose Task` on `/` (the orchestrator vets and queues it), reprioritize or refine descriptions in **Manage Task** on `/task/{id}`, prune dead branches with `End`, inspect verified concepts in `/memory?tab=graph`, or conclude early with **Publish report** (`erebor publish`).

---

## Architecture & Responsibilities

```mermaid
flowchart TD
    Boot[Startup: Register · Sync max_requeues & pricing · Publish agent_types · Reset orphan running tasks]
    Tick[Poll Loop Tick every poll_interval]
    Budget{Run active &<br/>within budget?}
    Decomp["1. _create_work<br/>Initial decompose + iterative DAG expansion"]
    Vet["2. _vet_proposed_tasks<br/>Approve or reject proposed tasks (parallel)"]
    Verify["3. _verify_completed_tasks<br/>Judge VERIFIED / INCOMPLETE / INCORRECT (parallel)"]
    Fail["4. _handle_failed_tasks<br/>Requeue under cap or split into rewrites + rewire DAG"]
    Done["5. _check_completion<br/>Decide if research question is answered -> build & publish report"]

    Boot --> Tick
    Tick --> Budget
    Budget -- No --> Stop[Idle / Stop]
    Budget -- Yes --> Decomp --> Vet --> Verify --> Fail --> Done --> Tick
```

**Source modules:** `src/erebor/orchestrator.py`, `src/erebor/prompts/orchestrator.py`, `src/erebor/config.py`, `src/erebor/client.py`, `src/erebor/cli.py`.

---

## Starting the Orchestrator

Always launch the orchestrator from `my_run/agents/orchestrator/` so its log (`orchestrator.log`) and persistent identity (`.erebor_orchestrator_id`) stay isolated from the daemon's `queue/` directory and worker directories:

```bash
cd my_run/agents/orchestrator

# Unified CLI
erebor orchestrator --config ../../configs/orchestrator.toml

# Standalone console script
erebor-orchestrator --config ../../configs/orchestrator.toml

# Optional explicit log path
erebor orchestrator --config ../../configs/orchestrator.toml --log-file orchestrator.log
```

### CLI Options & Environment Variables

| Option / Env | Default | Purpose |
| --- | --- | --- |
| `--config PATH` | `$EREBOR_ORCHESTRATOR_CONFIG` or `orchestrator.toml` | Path to `orchestrator.toml` |
| `--log-file PATH` | `[logging].file` or `orchestrator.log` | Log file path (resolved relative to `cwd`) |
| `--reset-running` | `false` | Force-reset all currently `running` tasks back to `queued` on startup (default only reclaims expired leases, leaving live workers undisturbed) |

### Persistent Identity

On startup, the orchestrator reads or creates `.erebor_orchestrator_id` in its working directory and registers with the daemon (`agent_type="orchestrator"`). Restarting from the same directory preserves its agent row and heartbeat history in the dashboard (`/orchestrator`).

---

## Configuration (`orchestrator.toml`)

Sample file: [`configs/orchestrator.toml`](../configs/orchestrator.toml).

> **TOML scoping rule:** Keep all root-level scalar keys **above** any `[section]` headers.

### Root Keys

| Key | Default | Description |
| --- | --- | --- |
| `daemon_endpoint` | `"http://127.0.0.1:8000/mcp"` | MCP URL of the running daemon (set to `http://<daemon-host>:8000/mcp` when running on a separate machine) |
| `daemon_api_key` | `""` *(or `EREBOR_MCP_API_KEY`)* | Optional API key matching `[mcp].api_key` in `erebor.toml` |
| `poll_interval` | `1.0` | Seconds between queue-management ticks |
| `max_concurrent_judgements` | `4` | Max concurrent LLM vetting/verification calls per tick (`asyncio.Semaphore`) |
| `max_followup_depth` | `5` | Max rewrite/follow-up chain depth for a single failed task |
| `max_requeues` | `None` *(inherits daemon)* | Optional override for per-task retry cap; defaults to `erebor.toml`'s `max_requeues` synced via `register_agent` |
| `escalate_on_requeue` | `true` | Automatically bumps task difficulty one tier (`easy → medium → hard`) on requeue/rewrite |
| `max_decomposition_tasks` | `60` | Total task ceiling to grow the DAG toward (`0` = unlimited) |
| `max_decomposition_per_call` | `15` | Max sub-tasks emitted by a single decompose or expand call |
| `max_decomposition_depth` | `10` | Max depth of iterative topic expansion |
| `allow_early_stop` | `true` | Periodically checks `_decide_complete` once a verified foundation exists and halts DAG expansion early when the research question is sufficiently answered |

### Sections

- **`[llm]`** — Model used for decomposition, expansion, vetting, verification, rewriting, completion checks, and report synthesis (`api_key`, `base_url`, `model`, `temperature` default `0.2`, `timeout`, `max_retries`, `max_input_tokens` default `128000`, `max_output_tokens` default `8192`, `context_length = max_input_tokens + max_output_tokens`, `reasoning_effort`, `ca_file`). Validated at startup via a 1-token `ping()` — `erebor orchestrator` exits with an error if `api_key` is missing or the endpoint is unreachable.
- **`[difficulty]`** — Target percentage mix passed to the LLM during decomposition/expansion: `easy = 55`, `medium = 30`, `hard = 15`. The orchestrator preserves the LLM's assigned difficulties without forcibly downgrading them.
- **`[logging]`** — `file` (optional, defaults to `orchestrator.log`), `level` (`"INFO"`).
- **`[prompts]`** — Optional prompt customization (`dir = "prompts"`, `base_system_prompt`, `base_system_prompt_file`, `append_system_prompt`, `append_system_prompt_file`). Drop `.md` files into `prompts/orchestrator/` (`approve.md`, `verify.md`, `decompose.md`, `expand.md`, `rewrite.md`, `decide_complete.md`, `report_intro.md`) to override orchestrator prompts, or into `prompts/agents/` (`base.md`, `append.md`, `<agent_type_id>.md`) to customize worker prompts. Scaffold defaults with `erebor prompts --export all`.
- **`[skills]`** — Single source of truth for worker skills (`dir = "skills"`, `global_skills = [...]`, `disabled_skills = [...]`). Every custom skill lives in `<dir>/<name>/SKILL.md` with **required** YAML frontmatter (`name` and `description`) — invalid `SKILL.md` files raise a `ValueError` on orchestrator startup.
- **`[tools.<name>]`** — Single source of truth for worker tool definitions (`type = "builtin" | "http" | "mcp"`). Published to the daemon on startup via `set_tool_configs` so workers inherit HTTP tools and auto-discover external MCP server tools (`mcp__<name>__<tool>`) without duplicating `[tools.*]` in `agent.toml`.
- **`[[agent_types]]`** — Specialist agent personas (`id`, `name`, `description`, `system_prompt`, `system_prompt_file`, `replace_base_prompt`, `tools`, `skills`, `disabled_skills`). On startup, the orchestrator resolves and publishes these (including custom prompts and both wired and on-demand skills) to the daemon via `set_agent_types`, so worker agents inherit them automatically.

---

## Startup Handshake

When `Orchestrator.run_forever()` starts:

0. **Verifies LLM & validates skills:** Validates all `<skills_dir>/<name>/SKILL.md` frontmatter (`name` + `description` required) and runs `llm.ping()` to confirm `[llm]` credentials and connectivity — exiting immediately with a clear error if either fails.
1. **Registers itself** via `register_agent(name="orchestrator", agent_type="orchestrator", ...)`.
2. **Syncs daemon settings:** Inherits `max_requeues` (if unset locally), global `[budget]` caps, and per-model `[pricing.*]` rates from `erebor.toml`.
3. **Publishes `[[agent_types]]` & `[tools.*]`:** Calls `set_agent_types` (embedding resolved prompt files, wired custom skills, and on-demand `available_skills` inline for remote workers) and `set_tool_configs` (publishing all `[tools.*]` definitions) so all worker processes receive the exact personas, prompts, tool definitions, and skills.
4. **Orphan recovery:** Calls `requeue_running_tasks(force=False)` to reclaim only expired `running` leases (leaving live workers undisturbed). Pass `--reset-running` to force-reset all `running` tasks back to `queued`.
5. **Emits heartbeats:** Sends `orchestrator_heartbeat` throughout every tick so `/orchestrator` shows live status (`active` vs `stuck`) and current action.

---

## Tick Loop Phases

Every `poll_interval` seconds, `_tick()` reads `erebor://run` and `erebor://tasks` (lean view), periodically reclaims any expired `running` worker leases (`requeue_running_tasks(force=False)` every 15s, both while `running` and while `paused`), and executes five phases (when `paused`, it continues verifying `completed` tasks while holding decomposition, vetting, and completion transitions):

### 1. Decomposition, Iterative DAG Expansion & Cross-Pollination (`_create_work`, `_expand_work`, `_maybe_cross_pollinate`)
- **Initial decomposition:** Once per research question (if no active tasks exist), injects the actual configured `[[agent_types]]` and tool lists (`_configured_roles_block()`) and calls `DECOMPOSE_SYSTEM` to produce up to `max_decomposition_per_call` sub-tasks in strict pipe-delimited format:
  ```text
  TYPE | DIFFICULTY | TITLE | description | depends_on: #k
  ```
  Intra-batch `#k` references are rewritten to real database task IDs and wired via `add_dependencies`. Computational/validation tasks (scripts, simulations, unit tests, benchmarks) emitted with a non-executing role are automatically promoted to `code` when `code` is in the allowed role pool.
- **Grounded iterative expansion:** While `len(tasks) < max_decomposition_tasks` (and early-stop has not triggered), picks one unexpanded **`verified`** task (`children_generated == 0` and `dag_depth < max_decomposition_depth`, where `dag_depth` is measured from root tasks in `task_dependencies`), fetches its full payload via `get_task_detail`, queries the **Knowledge Graph** (`query_graph`) for canonical entities and `CONTRADICTS` gaps, and calls `EXPAND_SYSTEM` with existing task titles (to prevent duplicates) and current vs. target `[difficulty]` counts. When a human clicks **Generate more tasks** in the dashboard, the orchestrator fulfills that `expand_request` quota even if `max_decomposition_tasks` or early-stop was reached.
- **Periodic KG cross-pollination (`_maybe_cross_pollinate`):** Every `25` newly verified tasks (while under `max_decomposition_tasks`), calls `get_kg_bridges` to fetch 2-hop shared-symbol/shared-assumption bridges, contradiction propagation chains, and theory-only gaps, spawning 1–2 targeted cross-branch synthesis or conjecture-testing tasks.
- **Human steering & Q&A (`_handle_orchestrator_messages`):** Processes pending **Active Direction** and **Ask About the Swarm** messages from `/orchestrator` (`get_pending_orchestrator_messages` / `reply_orchestrator_message`). Persistent `steering_direction` is injected into future decomposition, expansion, and verification prompts; direction-spawn requests honor the operator's specified `requested_count` (topping up across follow-up batches if needed) and **intentionally bypass `max_decomposition_tasks`**.
- **No forced difficulty downgrading:** Every task keeps the `easy`/`medium`/`hard` difficulty chosen by the LLM.
- **Routing discipline:** `AGENT_CAPABILITIES` enforces tool boundaries (e.g., never assigning Monte Carlo simulations or measured-runtime tasks to `research`, which lacks `execute`, and framing `planner` proofs as *"derive and prove, or falsify with a counterexample and prove the sharpest corrected version"*).

### 2. Vetting Proposed Tasks (`_vet_proposed_tasks`)
- Evaluates `proposed` tasks (e.g., submitted from the dashboard `+ Propose Task` drawer) concurrently up to `max_concurrent_judgements`.
- Rejects trivial descriptions (< 10 chars), exact title duplicates, or tasks failing `APPROVE_SYSTEM` (checked against existing titles and semantic hits from `search_context`).
- Calls `approve_task` (`proposed → queued`) or `reject_task`.

### 3. Concurrent Verification Gate (`_verify_completed_tasks`)
- Spawns non-blocking background verification tasks (`_in_flight_verifications`) for each newly `completed` task so staggered completions verify **in parallel across ticks** (bounded by `max_concurrent_judgements` via `self._judge_sem`) without stalling heartbeats, vetting, or subsequent ticks. Each task fetches its full payload (`get_task_detail`, including up to 4,000 chars of `last_execute.log` / `exec_stdout.txt` ground-truth container output) and relevant canonical **Knowledge Graph** entities (`query_graph`), runs `_verify` under a per-judgement wall-clock deadline matching `[llm].timeout` (fallback `300s` if unset/non-positive), and applies its verdict immediately as soon as it finishes. Including the KG lets the verifier catch cross-branch notation drift, flipped assumptions, or contradicted theorems.
- `VERIFY_SYSTEM` returns one of three verdicts on line 1 (`VERDICT: actionable reason`):
  - **`VERIFIED`:** Calls `verify_task` (transitions to `verified`, embeds chunks in ChromaDB, extracts KG nodes/edges) and records the verdict.
  - **`INCOMPLETE`:** Under `max_requeues`, requeues the task (`seed_resume=True` so the next worker continues from its partial result, appending `[orchestrator note: ...]` and escalating difficulty if `escalate_on_requeue = true`).
  - **`INCORRECT`:** Under `max_requeues`, requeues the task with `clear_result=True` (fresh retry with the specific rejection reason appended and difficulty escalated).
  - **At `max_requeues`:** Marks the task `failed` and invokes `_replace_failed_task` to split/rewrite it.
- Empty results or raw internal reasoning fallbacks are automatically caught before wasting a verification call.

### 4. Failure Handling, Rewrites & DAG Rewiring (`_handle_failed_tasks`, `_replace_failed_task`)
- **Transient failures** (e.g., worker hit an LLM error while `requeue_count < max_requeues`): automatically requeued with difficulty escalation.
- **Exhausted failures** (`requeue_count >= max_requeues`):
  1. Gathers all prior rejection notes (`_failure_reasons`).
  2. If `followup_depth < max_followup_depth`, calls `REWRITE_SYSTEM` to split the failed task into 1–3 smaller replacement tasks (`<orig_id>.01`, `<orig_id>.02`, …) with `followup_of = orig_id` and `followup_depth + 1`.
  3. Calls `replace_dependencies` on every downstream dependent of the failed task so the DAG re-wires cleanly onto the replacement tasks without deadlocking.

### 5. Completion Check, Early Stopping & Report Publishing (`_maybe_early_stop`, `_check_completion`, `_build_report`)
- **Autonomous early stopping (`allow_early_stop = true`):** Once a verified foundation exists (`>= max(8, min(15, ceiling // 3))` verified tasks, re-checked every 5 newly verified tasks), the orchestrator builds a findings digest + canonical KG summary and asks `DECIDE_COMPLETE_SYSTEM` whether the research question is already sufficiently answered. If `YES`, it halts further DAG expansion so remaining queued/running tasks finish cleanly and the run publishes early instead of expanding all the way to `max_decomposition_tasks`.
- **Final completion & human-in-the-loop steering:** When the queue has no `proposed`, `queued`, `running`, or `completed` tasks remaining (and at least one `verified` task exists), builds a compact digest of verified findings and asks `DECIDE_COMPLETE_SYSTEM` whether the research question is sufficiently answered.
- If `YES`, generates an executive introduction (`REPORT_INTRO_SYSTEM`), compiles all verified task deliverables into structured Markdown, and calls `publish_report` (marking the run `answered`).
- If `NO`, marks the run `awaiting_steering` and waits for human input on the dashboard — use **Generate more tasks** (specifying `N` tasks) to expand the DAG further, or **Publish report** (`erebor publish`) to conclude as-is.

---

## Cost & Usage Accounting

Every LLM call in the orchestrator records token/cost deltas through a background `UsageReporter` thread that pushes `report_usage` to the daemon's global budget. If the daemon's `[budget]` is exhausted, the orchestrator stops queueing/judging immediately.

---

## Troubleshooting

- **Dashboard shows orchestrator `stuck`:** The orchestrator has not sent a heartbeat within `orchestrator_stale_seconds` (default 60s). Check `orchestrator.log` for hung LLM calls or MCP connection errors; per-judgement calls time out after `[llm].timeout` (fallback `300s` if unset/non-positive).
- **Tasks stuck in `completed` (awaiting verification):** Ensure `erebor orchestrator` is running and connected to the same `daemon_endpoint`.
- **High requeue rate on a specific agent type:** Inspect `/analytics` (Recent Retries & Issues) and `/task/{id}` (Review history) — rejection reasons are persisted verbatim in `task_verdicts`.
- **Worker agents don't see updated `[[agent_types]]`:** Restart `erebor orchestrator` first (so it calls `set_agent_types` on the daemon), then restart workers (or wait for their next `claim_task`, which also refreshes `agent_types`).
