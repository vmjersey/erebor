# Task Queue & Scheduling Guide

The **Erebor Task Queue** is a persistent, SQLite WAL-backed priority DAG queue (`src/erebor/store/db.py`) owned by the daemon. It coordinates every task from initial decomposition or proposal through worker execution, lease management, crash recovery, and orchestrator verification.

![Erebor Queue Control Room](../assets/queue_dashboard.png)

---

## 1. Task State Machine

Every task moves through a strict state machine enforced by `TaskStore.transition()` and logged to `audit.jsonl`:

```text
proposed ──(approve_task)──▶ queued ──(claim_task)──▶ running ──(submit_result)──▶ completed ──(verify_task)──▶ verified
                                ▲                        │                             │
                                │     (release_task /    │                             │
                                │      expired lease)    │                             ▼
                                └────────────────────────┘                       (requeue_task
                                ▲                                                 or fail_task)
                                │                                                      │
                                └──────────(requeue / dashboard Requeue)───────────────┴──▶ failed / removed
```

| State | Meaning | Claimable? | Indexed in Memory/KG? |
| :--- | :--- | :---: | :---: |
| **`proposed`** | Submitted via `+ Propose Task` or `propose_task`; awaiting orchestrator vetting | No | No |
| **`queued`** | Approved and waiting for a worker (claimable once all `depends_on` parents are `verified`) | **Ready only** | No |
| **`running`** | Actively leased by a worker (`lease_owner`, `lease_until`) | Expired leases only | No |
| **`completed`** | Worker submitted `result.md`; awaiting orchestrator verification | No | No |
| **`verified`** | Passed orchestrator verification; unblocks downstream dependents | No | **Yes** |
| **`failed`** | Exhausted `max_requeues` or fatal error (terminal unless manually requeued) | No | No |
| **`removed`** | Cancelled/pruned by orchestrator or dashboard **End** (terminal unless manually requeued) | No | No |

> **Verified-Only Rule:** Only `verified` tasks are embedded into ChromaDB (`search_context`) and extracted into the Research Knowledge Graph (`query_graph`). Requeueing or failing a task automatically deletes its ChromaDB chunks and task-sourced KG entries.

---

## 2. Dependency DAG & Priority Scheduling

Tasks form a directed acyclic graph via `task_dependencies` (`depends_on` parent links):

- **Dependency gating (`ready_queued()`):** A `queued` task is only claimable once **every** parent listed in its `depends_on` set reaches `verified`. Tasks with unsatisfied parents show up as **Blocked** in the Queue sidebar with clickable `Blocked by` parent links.
- **Permanently blocked detection:** If any parent reaches `failed` or `removed`, the dashboard flags the blocked child as **`never runs`** so you can prune or requeue the upstream parent (or let the orchestrator's failed-task rewriter automatically re-wire dependencies via `replace_dependencies`).
- **DAG depth (`task_dag_depth`):** Computed dynamically from root tasks (`depth = 0`) using longest-path depth across `task_dependencies`. Grounded orchestrator expansion stops expanding branches once `depth >= max_decomposition_depth`, and the `/dag` visualizer layers nodes top-to-bottom by this depth.
- **Claim ordering:** `claim_next()` selects the highest-priority eligible task sorted by `(-priority, id)` (highest numeric `priority` first, oldest task ID breaking ties).
- **Worker specialization filters:** Workers started with `--types` (`allowed_types`) and/or `--difficulties` (`allowed_difficulties`) only claim matching tasks, allowing heterogeneous worker pools to share one queue.

![Erebor Task Dependency DAG](../assets/DAG_dashboards.png)

---

## 3. Leases, Heartbeats & Crash Recovery

Workers never hold indefinite locks on tasks:

- **Lease TTL:** Each claimed task gets a lease of **`lease_ttl_seconds`** (default **`240s`**, configured in `erebor.toml`).
- **Background renewal:** While a worker is alive and working on a task (including waiting on slow LLM turns or Podman containers), a background thread renews the lease every `lease_ttl_seconds / 4` (**60s** by default) via `renew_lease`.
- **Clean release (`Ctrl-C` / LLM error):** If a worker shuts down cleanly or encounters an LLM connectivity error, it calls `release_task` to return the task immediately to `queued` and saves any unfinished draft as `partial_result.md` (`resume_context`) so the next worker can continue.
- **Crash recovery & automatic reaping:** If a worker process dies abruptly and its `lease_until` lapses:
  1. Another live worker's `claim_next()` can automatically adopt the expired `running` task (receiving `recovered=True` along with prior activity/artefacts).
  2. The orchestrator's `_tick()` periodically calls `requeue_running_tasks(force=False)` (every 15s, both while `running` and while `paused`) so dead leases are promptly moved back to `queued` even when no workers are claiming.
  3. Daemon and orchestrator startups also reclaim expired leases safely by default (`--reset-running` on `erebor orchestrator` forces all `running` tasks back to `queued`).

---

## 4. Run Lifecycle & Soft Pause

The queue enforces run-level lifecycle state (`run_state.status`):

| Run Status | New `claim_task` Calls | Active `running` Tasks | Orchestrator Behavior |
| :--- | :--- | :--- | :--- |
| **`idle`** | Allowed (standalone/test) | N/A | Waiting for `start_run` / **Start** |
| **`running`** | Allowed | Run normally | Full loop (decompose, vet, verify, expand, steer) |
| **`paused`** | **Blocked** (`claimed: False`) | Finish & submit naturally | **Continues verifying `completed` tasks** & reclaiming expired leases; holds decomposition, vetting, and completion |
| **`answered`** | **Blocked** | Finish naturally | Winds down (can be resumed via **Generate N tasks** steering) |
| **`ended`** | **Blocked** | Finish naturally | Winds down |
| **`budget_exhausted`** | **Blocked** | Finish naturally | Winds down |

### Auto-Pause on Fatal LLM Auth/Quota Errors
If a worker receives an HTTP **`401`**, **`402`**, or **`403`** auth/credit/key-limit error from its LLM endpoint, it automatically calls the `pause_run` MCP tool to soft-pause the run (stopping all workers from spin-looping claims) and backs off exponentially (`30s → 60s → … → 300s`). Transient transport errors (`429`, `5xx`, timeouts) back off exponentially (`5s → … → 120s`) without pausing the run.

---

## 5. Requeueing & Difficulty Escalation

- **Orchestrator requeues:** When verification returns `INCOMPLETE` or `INCORRECT` and `requeue_count < max_requeues`, the orchestrator calls `requeue_task`, incrementing `requeue_count`, appending the actionable `[orchestrator note: ...]` feedback to the task description, and escalating difficulty (`easy → medium → hard`) when `escalate_on_requeue = true`.
- **Manual dashboard requeue:** From `/task/{id}` → **Manage Task**, you can edit a task's priority or description and click **Requeue Task** (`POST /requeue`) on any `completed`, `failed`, `verified`, or `removed` task — clearing its old result, ChromaDB chunks, and KG entries so a worker runs it fresh.

---

## 6. Queue Control Room (`/`) & CLI

On the Queue page (`/`):
- **Left Sidebar:** Clickable state counts (`All`, `In queue`, `Ready`, `Blocked`, `Running`, `Awaiting verification`, `Verified`, `Failed`, `Removed`) and difficulty filters (`Easy`, `Medium`, `Hard`) with hover tooltips.
- **Center Table:** Search (`#id`, title, description), agent-type/state/difficulty/sort filters, `+ Propose Task` drawer, `Blocked by` parent links, requeue counts, and quick `End` actions.
- **Right-Hand Controls Panel:** Live status pill with **▶ Start**, **⏸ Pause** (soft pause), **⏹ Stop** (with confirmation), and **Publish Report** buttons.

From the CLI:
```bash
erebor status          # Queue state counts, run status, and progress
erebor agents          # Live worker fleet and active leases
erebor budget          # Token/USD spend vs. [budget] caps
```

See also: [Dashboard & Steering](dashboard.md), [Orchestrator Guide](orchestrator.md), [Worker Guide](workers.md), and [MCP Protocol Reference](mcp-api.md).
