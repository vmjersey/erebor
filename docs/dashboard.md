# Web Dashboard & Human-in-the-Loop Steering

The Erebor daemon serves a built-in **FastAPI Web Dashboard** (default `http://127.0.0.1:8080`, dark/light theme toggle, configurable auto-refresh) for real-time observability and live human steering without stopping the swarm.

---

## Pages & Capabilities

### 1. Queue (`/`)
The primary control room for the active run:
- **Run Progress Banner:** Shows run status (`running`, `paused`, `answered`, `ended`, `budget_exhausted`), research question, verified completion percentage, cumulative USD spend, and a segmented progress bar (`Verified`, `Running`, `Awaiting`, `Queued`, `Failed`).
- **Awaiting Steering Banner:** Appears automatically when all active tasks finish and the orchestrator's completion check determines more work may be needed — lets you immediately **Generate N tasks** or **Publish report**.
- **Right-Hand Controls Panel:** Dedicated **Start**, **Pause**, **Stop**, and **Publish Report** buttons for live run lifecycle control:
  - **Start (`POST /run/start`):** Resumes a `paused` run or starts an `idle` run using the configured question.
  - **Pause (`POST /run/pause`):** Soft-pauses a `running` run — blocks new worker `claim_task` calls and holds new task generation/vetting while letting already-running tasks finish and allowing the orchestrator to continue verifying completed tasks.
  - **Stop (`POST /run/stop`):** Ends the run (`ended`) with a confirmation prompt, stopping further claiming and orchestration.
  - **Publish Report (`POST /publish-report`):** Compiles and publishes the final report from verified tasks and redirects to `/report`.
- **Clickable Sidebar:** Instant filters for every state (`All`, `In queue`, `Ready`, `Blocked`, `Running`, `Awaiting verification`, `Verified`, `Failed`, `Removed`) and difficulty (`Easy`, `Medium`, `Hard`), each with hover tooltip definitions.
- **Search & Filters:** Filter by `#id`, title, or description text, agent role, state, difficulty, and sort order (including **Completed** timestamp).
- **`+ Propose Task` Drawer:** Inject a new research task mid-run into `proposed` state (vetted and queued by the orchestrator).
- **Task Table:** Displays `Blocked by` parent links (flagging permanently blocked tasks as `never runs`), requeue counts, **`Completed (UTC)`** timestamps for finished tasks, stale unverified markers, and a quick `End` button.

![Queue Dashboard](../assets/queue_dashboard.png)

### 2. Task Dependency DAG (`/dag`)
Interactive layered `<canvas>` visualizer backed by `/dag/api`:
- Arranges tasks top-to-bottom by true **DAG depth from root tasks** (`depth = 0` at top).
- Nodes are color-coded by state (`verified`, `running`, `completed`, `queued`, `proposed`, `failed`, `removed`) with directed `depends_on` arrows.
- Supports **pan** (drag canvas), **zoom** (scroll wheel or `+`/`−` buttons), **Fit**, and a **Task Inspector** sidebar showing agent type, difficulty, depth, requeue count, parent dependencies, and a direct link to `/task/{id}`.

![Task Dependency DAG](../assets/DAG_dashboards.png)

### 3. Task Drill-Down (`/task/{id}`)
Complete audit view for a single task:
- **Manage Task Drawer:**
  - **Update Priority:** Reprioritize queued work on the fly.
  - **Edit Description:** Refine instructions or success criteria before requeueing.
  - **Requeue Task (`POST /requeue`):** Available for `completed`, `failed`, `verified`, or `removed` tasks — clears the current result, deletes stale ChromaDB chunks and KG entries for the task, and transitions it back to `queued`.
  - **End Task (`POST /end`):** Marks the task `removed`.
- **Result:** Full deliverable with one-click **Copy**.
- **Usage:** Per-model token and cost attribution for this task.
- **Live Activity & Raw Transcript:** Server-Sent Events (`/task/{id}/stream`) streaming tool calls, Podman executions, nudges, verification verdicts, and raw LLM tokens in real time.
- **Review History & Artefacts:** Full orchestrator verdict log plus a collapsible, scrollable **Artefacts** card sorted newest-first with **`Completed (UTC)`** timestamps and inline viewer/downloader for every saved artefact (`result.md`, `last_execute.log`, Python scripts, plots, and nested subdirectory files).

### 4. Agents (`/agents`)
Live worker fleet view:
- KPI strip: `Total Agents`, `Working`, `Idle`, `Active Leases`, with `All` / `Working` / `Idle` filters.
- Each worker card displays PID, hostname, UID, workdir, claimed task count, active task link, elapsed runtime, lease countdown, model/token/cost burn, and a live mini activity feed (or last completed task when idle).

### 5. Orchestrator (`/orchestrator`)
- Displays orchestrator liveness (`active` vs `stuck`, based on `orchestrator_stale_seconds`), heartbeat age, current action, and a live-polling activity log (`/orchestrator/api`).
- **Active Direction (`POST /orchestrator/direction`):** Persist steering guidance injected into future orchestrator decomposition, expansion, and verification prompts, or specify a custom **`Tasks: N`** count (`1–100`) and click **Save & Create Tasks** to spawn `N` new tasks immediately (bypassing `max_decomposition_tasks`).
- **Ask About the Swarm (`POST /orchestrator/ask`):** Interactive Q&A panel backed by `orchestrator_messages` where you can ask about queue progress, bottlenecks, findings, or request targeted tasks; responses and created task links poll in live.

### 6. Verified Memory Explorer (`/memory`)
Two tabs for inspecting verified-only memory:
- **Semantic Search (`/memory`):** KPI strip including **Memory Tokens** (estimated total tokens across all verified tasks), plus direct ChromaDB search with agent-type, Top-K, and cosine-distance cutoff filters, similarity percentage bars, and highlighted matching terms (`/memory/api`).
- **Knowledge Graph (`/memory?tab=graph`):** Interactive force-directed `<canvas>` plot with drag/pan/zoom, hover neighborhood isolation, a directional triple filter bar (`From entity — Relation → To entity`), live Node Inspector, and entity cards (`/memory/kg/api`, `/memory/kg/graph`).

<table>
  <tr>
    <td align="center" width="50%">
      <img src="../assets/semantic_search.png" alt="Semantic Search"/>
      <br/>
      <em>Semantic Search (<code>/memory</code>)</em>
    </td>
    <td align="center" width="50%">
      <img src="../assets/kg_search.png" alt="Research Knowledge Graph"/>
      <br/>
      <em>Knowledge Graph (<code>/memory?tab=graph</code>)</em>
    </td>
  </tr>
</table>

### 7. Report & Paper (`/report`, `/paper`)
Switch between **Final Report** (`/report`) and **Research Paper** (`/paper`) via sub-tabs under the **Report** nav item — includes rendered Markdown views, `.md` downloads (`/report/download`, `/paper/download`), a **Max loops** (`max_turns`) input beside **Create / Re-generate Paper** (`POST /create-paper`), a persistent **Paper History** table (`paper_versions`) with in-place version switching (`/paper/api?v=N`, `/paper/download?v=N`), and live background paper generation. `POST /create-paper` requires a configured live LLM API key on the daemon (returning `HTTP 503` otherwise) and automatically writes `<artefacts_path>/paper.md` on completion. (`/run` redirects to `/`.)

### 8. Analytics & Usage (`/analytics`)
Unified observability and spend page (`/usage` redirects to `/analytics`):
- **Budget & Usage KPIs:** Total tokens in/out, total tokens and USD spend with `[budget]` cap progress gauges, SVG **Cost Share by Model** donut chart, **Tasks Solved by Model** card (solved/verified count, share bar, failed, verify rate, 1st-pass rate, total tasks, and attributed cost per winning model), and **By model** / **By task** spend tables.
- **Run Efficiency & Diagnostics:** Verification pass rate, 1st-pass verified rate, throughput (`verified/hr`), average task duration, cost per verified task, productive vs. failed spend, SVG **Task State Distribution** and **Cost by Agent Type** donuts, actual vs. target difficulty mix bar, **Skill Effectiveness (On-Demand `load_skill`)** table (loads, tasks, verify rate, 1st-pass rate, avg requeues, and attributed cost per skill), slow/stuck task detector, and recent retries/issues table.

![Analytics Dashboard](../assets/analytics_dashboard.png)

---

## Human-in-the-Loop Steering Workflows

| Goal | How to Steer |
| --- | --- |
| **Orchestrator paused (`Awaiting Steering`)** | Click **Generate tasks** (enter `N`, e.g. `5` or `10`) on `/` to let the orchestrator expand further, or click **Publish report** to finish immediately. |
| **Fix a weak or failed task** | Open `/task/{id}` → **Manage Task** → refine the description → click **Requeue Task**. |
| **Inject a new idea mid-run** | Open `+ Propose Task` on `/` (the orchestrator vets and queues it on the next tick). |
| **Prune a dead branch** | Click **End** on the task row or inside `/task/{id}` → **Manage Task**. |
| **Tune worker LLM models** | Check `/analytics` → **Performance & Cost by Difficulty** and **Performance by Agent Type** to spot high requeue rates or expensive tiers. |
