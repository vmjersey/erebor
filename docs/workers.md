# Erebor Worker Agents (`erebor agent`)

**Erebor Worker Agents** are independent, horizontally scalable MCP client processes that claim dependency-ready tasks from the daemon, run multi-turn native tool-calling loops (with Podman-sandboxed Python execution), and submit finished deliverables for orchestrator verification.

---

## Architecture & Execution Loop

```mermaid
flowchart TD
    Boot[Startup: Load/create .erebor_agent_id · Ping LLM · Register & inherit podman/pricing/agent_types]
    Claim[Poll claim_task]
    Idle[Sleep & retry]
    Select["Select LLM by task difficulty<br/>([llm.easy] | [llm.medium] | [llm.hard])<br/>Start background lease renewal thread"]
    Context["Assemble prompt:<br/>AGENT_SYSTEM + persona + skills +<br/>parent_results + resume_context + search_context"]
    Loop["Native tool-calling loop<br/>(query_graph · search_context · fetch_arxiv ·<br/>arxiv_search · web_search · read · write · execute · HTTP)"]
    Guard{"Guardrails:<br/>• dup/cap guard<br/>• 2-turn tool warning<br/>• execute-after-write nudge<br/>• FAIL/False stdout nudge<br/>• finish=length adaptive retry"}
    Gate[Completion gate: 'Is the task complete? YES/NO']
    Final[Save result.md & upload staged artefacts]
    Submit[submit_result -> state='completed' · stop lease]

    Boot --> Claim
    Claim -- No ready task --> Idle --> Claim
    Claim -- Claimed --> Select --> Context --> Loop
    Loop --> Guard
    Guard -- Continue / Nudge --> Loop
    Guard -- Done --> Gate
    Gate -- NO --> Loop
    Gate -- YES --> Final --> Submit --> Claim
```

**Source modules:** `src/erebor/agent_loop.py`, `src/erebor/agents.py`, `src/erebor/skills/`, `src/erebor/podman_runner.py`, `src/erebor/tools/`, `src/erebor/prompts/agent.py`, `src/erebor/cli.py`.

---

## Launching & Scaling Workers

Launch workers from `my_run/agents/workers/` so worker subdirectories (`agent-1/`, `agent-2/`, …) and per-worker logs stay neatly grouped:

```bash
cd my_run/agents/workers

# Single worker
erebor agent --config ../../configs/agent.toml

# Pool of 8 parallel workers (auto-allocates agent-1 .. agent-8)
erebor agent -n 8 --config ../../configs/agent.toml

# Scale up mid-run: detects live PIDs and spawns agent-9 .. agent-16
erebor agent -n 8 --config ../../configs/agent.toml

# Specialized pools: pin a worker pool to specific roles and/or difficulties
erebor agent -n 4 --config ../../configs/agent.toml --name gpu-box --types code,planner --difficulties medium,hard
erebor agent -n 4 --config ../../configs/agent.toml --name laptop --types research,reviewer --difficulties easy

# Standalone console script
erebor-agent -n 4 --config ../../configs/agent.toml --name worker
```

### Running Workers on Remote Machines

Erebor is designed for **zero shared disk** between the daemon, orchestrator, and workers — all coordination happens over HTTP MCP:

1. On the daemon machine (`erebor.toml`), set `[mcp].host = "0.0.0.0"` and optionally `[mcp].api_key = "..."` (or `EREBOR_MCP_API_KEY`) to require `Authorization: Bearer` / `X-API-Key` authentication on `/mcp`.
2. On each remote worker machine (`agent.toml`), set `daemon_endpoint = "http://<daemon-host>:8000/mcp"` (plus `daemon_api_key = "..."` if MCP auth is enabled) and give each machine a distinct `--name` (e.g., `--name gpu-box` or `--name laptop`) so worker names don't collide in `/agents`.
3. **Specialize by machine capability:** Use `--types` / `allowed_types` and `--difficulties` / `allowed_difficulties` so machines without Podman claim only `research,reviewer` tasks, or a local GPU/vLLM box claims only `easy` tasks while cloud-API workers handle `medium,hard`.
4. **Scientific sandbox image:** Make sure `podman` is installed on each remote worker host running `code`/`planner` tasks and build `Containerfile.sandbox` (`podman build -t erebor-sandbox:latest -f Containerfile.sandbox .`) if `[podman.images]` uses `erebor-sandbox:latest`.
5. **Automatic MCP artefact staging (retained locally):** On `claim_task`, each worker stages prior task artefacts and parent dependency artefacts locally under `<workdir>/staged/task-<id>/` over MCP (`get_artefact`), mounts them into Podman at `/work` and `/work/parents/task-<pid>`, and recursively uploads newly created/modified text or binary artefacts (including files in subdirectories) back to the daemon via `save_artefact` — no NFS/SSHFS or shared disk is ever required. Staged task folders are kept on disk after `submit_result` for local debugging.

### CLI Options & Environment Variables

| Option / Env | Default | Purpose |
| --- | --- | --- |
| `--config PATH` | `$EREBOR_AGENT_CONFIG` or `agent.toml` | Path to worker configuration |
| `-n, --count INT` | `1` | Number of parallel worker subprocesses to spawn and supervise |
| `--name STR` | `"agent"` | Base worker name (`<name>-1`, `<name>-2`, … when `-n > 1`) |
| `--workdir DIR` | config `workdir` or `cwd` | Base identity/working directory |
| `--types LIST` | config `allowed_types` (all) | Comma-separated agent types this worker may claim (e.g. `code,planner`) |
| `--difficulties LIST` | config `allowed_difficulties` (all) | Comma-separated difficulties this worker may claim (e.g. `easy,medium`) |
| `--log-file PATH` | `agent-<name>-<uid8>.log` | Log file path (when `-n > 1`, splits into `<base>-1.log`, `<base>-2.log`, …) |

### Multi-Worker Supervision & Persistent Identities

- Each worker persists its UUID in `<workdir>/.erebor_agent_id` and its OS PID in `<workdir>/.erebor_agent.pid`.
- When launching `-n N`, Erebor checks both `.erebor_agent.pid` on disk and live PIDs reported by `erebor://agents` on the daemon for the local `hostname`, skipping occupied slots so you can scale horizontally without colliding identities.
- Pressing `Ctrl-C` (`SIGINT`) or sending `SIGTERM` forwards the signal cleanly to all supervised workers: each worker saves partial work to `partial_result.md`, calls `release_task` to return its `running` task back to `queued`, and exits cleanly.

---

## Configuration (`agent.toml`)

Sample file: [`configs/agent.toml`](../configs/agent.toml).

> **TOML scoping rule:** Keep root-level scalar keys **above** any `[section]` headers.

### Root Keys

| Key | Default | Description |
| --- | --- | --- |
| `daemon_endpoint` | `"http://127.0.0.1:8000/mcp"` | Daemon Streamable HTTP MCP endpoint |
| `daemon_api_key` | `""` *(or `EREBOR_MCP_API_KEY`)* | Optional API key matching `[mcp].api_key` in `erebor.toml` |
| `max_loop_iterations` | `5` *(sample: `10`)* | Max outer completion-check iterations per task |
| `max_tool_turns` | `0` *(auto: `max(3, max_loop_iterations * 3)`)* | Hard cap on tool-calling turns per task (`30` in sample config) |
| `stream_transcript` | `true` | Stream raw LLM deltas to `report_transcript` on non-tool turns |
| `workdir` | `""` | Optional explicit run/identity directory |
| `allowed_types` | `[]` *(all)* | Optional list of agent types this worker may claim (e.g. `["code", "planner"]`) |
| `allowed_difficulties` | `[]` *(all)* | Optional list of task difficulties this worker may claim (e.g. `["easy", "medium"]`) |

### LLM & Per-Difficulty Routing (`[llm]`, `[llm.easy]`, `[llm.medium]`, `[llm.hard]`)

Workers automatically route each claimed task to the LLM matching its `difficulty` (`easy`, `medium`, or `hard`). Any omitted field in `[llm.<difficulty>]` inherits from the base `[llm]` block:

```toml
[llm]
api_key = "..."
base_url = "https://openrouter.ai/api/v1"
model = "gpt-4o-mini"
temperature = 0.7
timeout = 390
max_retries = 1
max_output_tokens = 16384
reasoning_effort = "medium"   # optional: "low" | "medium" | "high"

[llm.easy]
model = "qwen/qwen3.7-flash"
reasoning_effort = "low"

[llm.medium]
model = "z-ai/glm-5.3-flash"
max_output_tokens = 32768

[llm.hard]
model = "qwen/qwen3.8-flash"
max_output_tokens = 32768
reasoning_effort = "medium"
```

### Researcher Tuning Tips (Difficulty Ladder & Reasoning Models)

- **Match model strength to difficulty:** Use a fast, inexpensive model on `[llm.easy]` (lookups, notation, standalone helpers), a solid coding/math model on `[llm.medium]`, and a strong reasoning model on `[llm.hard]` (proofs, bounds, adversarial benchmarks).
- **Avoid reasoning-token truncation:** Reasoning models count chain-of-thought toward `max_output_tokens`. Set `max_output_tokens = 16384` under `[llm]` and `24576–32768` under `[llm.hard]`.
- **Keep `timeout` above worst-case reasoning latency:** If you use `reasoning_effort = "medium"` or `"high"` with `max_output_tokens >= 32768`, set `timeout = 450–600` seconds so deep proof turns don't hit a client timeout right before emitting their final answer.
- **Monitor efficiency on `/analytics`:** Check **1st-Pass Rate**, **Cost / verified task**, and **Performance by Agent Type** on the dashboard to decide whether to promote a model tier or adjust `reasoning_effort`.

### Automatic Daemon Syncing

On `register_agent` (and refreshed on `claim_task`), workers automatically inherit:
- **`[podman]`** (`images`, `run_flags`, `timeout`) from `erebor.toml` (local `agent.toml` overrides win).
- **`[pricing.*]`** from `erebor.toml` for local cost estimation.
- **`[[agent_types]]`** published by the orchestrator (`set_agent_types`), so you do **not** need to duplicate agent personas in `agent.toml`.

---

## Tools & Skills

### Universal Memory Tools (Always Available)

| Tool | Purpose |
| --- | --- |
| `query_graph(query, kind, limit)` | Queries the verified SQLite Research Knowledge Graph for canonical `Symbol`, `Theorem`, `Algorithm`, `Assumption`, `Experiment`, and `Citation` entities plus their 1-hop typed relations |
| `search_context(query, k, agent_type)` | Semantic search over verified task chunks in ChromaDB |

### Built-In Gated Tools (Configured per `[[agent_types]]` `tools = [...]`)

| Tool | Implementation | Purpose |
| --- | --- | --- |
| `arxiv_search` | `tools/arxiv.py` | Search arXiv API by title/abstract |
| `fetch_arxiv` | `tools/arxiv.py` | Fetch full arXiv paper text via ar5iv HTML with automatic PDF parse fallback (`pypdf`), with optional `query` excerpting |
| `web_search` | `tools/web_search.py` | DuckDuckGo web search returning titles, URLs, and snippets |
| `execute` | `tools/execute.py` | Run Python code inside an isolated Podman container; captures stdout/stderr/exit code and saves `last_execute.log` |
| `read` | `tools/readwrite.py` | Read files from the task's workdir (`artefacts/task-<id>`) or read-only parent artefacts via `/work/parents/task-<pid>/<filename>` |
| `write` | `tools/readwrite.py` | Write text files into the task's workdir (`artefacts/task-<id>`) |

### Custom Zero-Code HTTP Tools (`[tools.<name>]`)

Define any REST API directly in `agent.toml` and include `<name>` in an agent type's `tools = [...]`:

```toml
[tools.crossref_search]
type = "http"
description = "Search CrossRef for scholarly works."
url = "https://api.crossref.org/works"
method = "GET"
headers = { Accept = "application/json" }
params = [
  { name = "query", in = "query", required = true },
  { name = "rows",  in = "query", default = 5 },
]
```

Supported parameter locations: `in = "query" | "path" | "header"`.

### External MCP Server Tools (Primary Literature & Domain Workflow)

For production research runs, **external MCP servers (`[tools.<name>]` with `type = "mcp"` in `orchestrator.toml`) are the recommended primary workflow** for literature search and domain tooling (for example, running `arxiv-mcp-server` for full-text/LaTeX section reading, citation graphs, and BibTeX export, with built-in `arxiv_search` / `fetch_arxiv` serving as the zero-setup fallback):

```toml
# orchestrator.toml
[tools.arxiv]
type = "mcp"
transport = "http"
url = "http://127.0.0.1:8120/mcp"
description = "arXiv search, full-text/LaTeX reader, and citation graph"
# Optional: restrict via allowed_types = ["research", "reviewer"] or by adding "arxiv" to [[agent_types]] tools = [...]
```

When synced on `register_agent` / `claim_task`, `ExternalMCPManager.discover_all()` ([`src/erebor/tools/mcp_client.py`](../src/erebor/tools/mcp_client.py)) queries `list_tools()` on each `type = "mcp"` tool entry (following HTTP redirects and supporting optional `headers` and `ca_file`), exposes filtered tools as `mcp__<name>__<tool>` in the agent's OpenAI tool schemas, and injects an **`AVAILABLE EXTERNAL MCP TOOLS`** usage guide (server description, tool names, required/optional arguments, and descriptions) into the agent's system prompt so agents know exactly when and how to call them.

### Prompt Skills: Wired vs. On-Demand (`load_skill`)

Workers receive all prompts and skills exclusively from the **orchestrator** (synced via the daemon — workers do not read local `prompts/` or `skills/` directories). Skills work in two complementary modes:

1. **Wired (always-on):** Skills listed in `[[agent_types]] skills = [...]` or `[skills] global_skills = [...]` in `orchestrator.toml` are eagerly injected verbatim into the agent's system prompt on turn 1.
2. **On-Demand (progressive disclosure via `load_skill`):** Any custom `skills/<name>/SKILL.md` (with required YAML frontmatter `name` and `description`) plus any built-in skills not already wired or disabled are presented in a compact `AVAILABLE ON-DEMAND SKILLS` index in the system prompt. When a task matches a skill's `description`, the agent calls the universal `load_skill(name)` tool to load its full instructions into context. Successful loads are recorded as `stage='skill'` events in `task_activity` and aggregated in the dashboard's **Skill Effectiveness** table on `/analytics`.

**Built-in skills (`src/erebor/skills/*.md`):**

| Skill | What it enforces |
| --- | --- |
| `prior_context_check` | Call `query_graph` and `search_context` first to align canonical symbols, assumptions, and notation |
| `proof_sanity_check` | Batch 1–3 Python sanity scripts with loud `assert`s, Falsify-First rule for false conjectures, causality/information-leakage checks, and no contradicting stdout |
| `exact_theorem_verification` | Verify verbatim theorem statements, constants, and polarity/sign/normalization conventions via `fetch_arxiv` + `query_graph` |
| `code_rigor_check` | Stateless Podman `pip list`, `read` parent modules before importing, no consecutive `write`s without `execute`, zero stubbing, compact stdout (`< 2,500` chars), verbatim final code + stdout |
| `adversarial_boundary_audit` | 5-point pre-submission checklist: degenerate/extreme inputs, base case & causality, sign/direction/monotonicity, domain/normalization invariants, and term-by-term scaling |

To inspect or scaffold editable `SKILL.md` templates, run `erebor skills` or `erebor skills --export all`.

---

## Podman Sandboxing (`src/erebor/podman_runner.py`)

LLM-generated Python code is **never** executed on the host. Every `execute` tool call runs in a **fresh, stateless `podman run --rm` container** (by design, for strict reproducibility — files written under `/work` persist across calls within the task, while in-memory Python state always resets):

- **Default sandbox flags:** `--network=none`, `--memory=512m`, `--cpus=1` (override via `[podman].run_flags`).
- **Timeout:** `[podman].timeout` (default `120s`).
- **Mounts:**
  - Task artefact workdir (`artefacts/task-<id>/`) bind-mounted read-write at `/work` (`-w /work`).
  - Each verified parent dependency's artefact directory mounted **read-only** at `/work/parents/task-<pid>` so downstream `code` tasks can import parent modules or load datasets directly.
- **Optional scientific Python image:** Build [`Containerfile.sandbox`](../Containerfile.sandbox) (`numpy`, `scipy`, `sympy`, `pandas`, `networkx`, `scikit-learn`, `matplotlib`):
  ```bash
  podman build -t localhost/erebor-sandbox:latest -f Containerfile.sandbox .
  ```
  and configure `[podman.images]` in `erebor.toml` with **fully-qualified image names**:
  ```toml
  [podman.images]
  default = "docker.io/library/python:3.12-slim"
  code    = "localhost/erebor-sandbox:latest"
  planner = "localhost/erebor-sandbox:latest"
  ```
- **Important — always use fully-qualified image names:** On Linux distros with Podman `short-name-mode = "enforcing"` (Fedora/RHEL/etc.), short names like `"python:3.12-slim"` or `"erebor-sandbox:latest"` fail inside non-interactive worker subprocesses with `exit_code 125 ("short-name resolution enforced but cannot prompt without a TTY")`. Prefix registry images with `docker.io/library/...` and locally built images with `localhost/...`.
- **Image & non-zero exit failure handling:** Image resolution/pull/missing-Python failures (`PodmanImageError`) and Podman/OCI infrastructure errors (`PodmanError` with `is_infra_error=True`, e.g., missing `podman` binary or exit codes `125`/`126`/`127`) immediately abort execution so container errors are never written into agent results, **release the task back to `queued`** (instead of marking the task `failed`), and back off that worker (`10s → … → 120s`). Script-level non-zero exit codes (e.g., Python tracebacks) allow the agent to debug in-loop (with a nudge), and if execution still ends with any non-zero exit code, the task is marked `failed` rather than submitted.
- **Custom resources, packages & GPU passthrough:** Override `[podman]` in `erebor.toml` (synced to all workers) or locally in `agent.toml` (for a GPU worker pool):
  ```toml
  [podman]
  timeout = 300
  # Higher memory/CPU limits and optional NVIDIA CDI GPU passthrough:
  run_flags = ["--network=none", "--memory=8g", "--cpus=4", "--device=nvidia.com/gpu=all"]
  ```
  To add domain Python packages (e.g. `torch`, `cvxpy`, `z3-solver`), append them to [`Containerfile.sandbox`](../Containerfile.sandbox) and rebuild `localhost/erebor-sandbox:latest`. *(Note: Podman is officially supported on Linux; Docker is untested/community-supported.)*

---

## Built-In Runtime Guardrails & Self-Correction

1. **Background Lease Renewal:** While working a task, a daemon thread calls `renew_lease` every `lease_ttl / 4` seconds. If a worker hard-crashes, its lease lapses after `lease_ttl_seconds` and another worker reclaims the task with prior transcript/artefacts intact.
2. **Duplicate & Per-Paper Fetch Guards:**
   - Blocks exact duplicate `web_search`, `arxiv_search`, `search_context`, and `query_graph` queries within a task.
   - Normalizes `arXiv:` prefixes and `vN` version suffixes on `fetch_arxiv`, blocking exact duplicates and capping distinct fetches per `arxiv_id` at **3 per task**.
3. **Adaptive `finish=length` Reasoning Recovery:** When a reasoning model exhausts `max_output_tokens` with empty content (`finish=length`), the harness automatically steps down `reasoning_effort` (`high → medium → low`) and doubles `max_tokens` (up to `32768`) on retries and finalization rather than looping into an empty submission.
4. **2-Turn Tool-Budget Warning:** At `tool_turns == max_tool_turns - 2`, injects a `TOOL BUDGET WARNING` so agents stop exploratory debugging and write their complete deliverable before hitting the cap.
5. **Execute-After-Write & Failing-Stdout Nudges:**
   - Nudges `code` agents if they finish without calling `execute` or after modifying files with `write` after their last `execute`.
   - Scans `last_execute.log` for explicit failure markers (`AssertionError`, `Traceback`, `: False`, `= False`, `ALL PASS ... False`, `FAIL`, `✗`) and nudges the agent once to fix the bug or report the counterexample before submitting.
6. **Fatal LLM Auto-Pause & Automatic Recovery Polling:**
   - When a worker hits a fatal auth/quota LLM error (`401`/`402`/`403`, e.g., OpenRouter insufficient credits or in-flight credit reservation limits), it releases its task back to `queued` and calls `pause_run(auto=True)` so queued tasks don't fail in a loop.
   - While `status == "paused"` and `auto_paused == True`, `_maybe_poll_llm_recovery()` pings the failing LLM (`client.ping()`, a 1-token completion check) every `30s`; as soon as the endpoint responds cleanly, it calls `resume_run(auto_only=True)`, clears worker backoff, and resumes claiming tasks automatically (never overriding a manual human pause).

---

## Planned Worker Enhancements

- **Worker-initiated task proposals (`propose_task`):** Exposing the daemon's `propose_task` MCP tool to `planner` and `reviewer` agents so they can propose targeted follow-up tasks (e.g., a counterexample search or missing ablation) into `proposed` for the orchestrator to vet.

---

## Troubleshooting

- **`podman binary not found` or container errors:** Install Podman and verify `podman info` succeeds; build `Containerfile.sandbox` if using `erebor-sandbox:latest`.
- **Reasoning model timing out on `[llm.hard]`:** Increase `timeout` under `[llm]` / `[llm.hard]` (e.g., `600` if `max_output_tokens = 65536`) or lower `reasoning_effort` / `max_output_tokens`.
- **Worker not claiming tasks:** Check `/agents` and `/` on the dashboard — queued tasks may be `blocked` waiting on unverified parent tasks, or `erebor status` may show the run is `ended` / `budget_exhausted`.
- **Logs & debugging:** Each worker writes its own `agent-<name>-<uid8>.log` with per-call token/cost/latency/finish-reason lines (`llm model=... in=... out=... cost=$... finish=... reasoning=... elapsed=...s`) and mirrors live progress to `/task/{id}` and `/agents`.
