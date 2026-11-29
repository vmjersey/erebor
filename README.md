<p align="center">
  <img src="assets/erebor-logo.svg" alt="Erebor Automated Research Factory" width="680"/>
</p>

<p align="center">
  <strong>An autonomous, multi-agent research factory </strong><br/>
  Decompose open research questions into verified task DAGs, run sandboxed experiments, and compile citation-audited research papers.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.11%2B-blue?style=flat-square" alt="Python 3.11+"/>
  <img src="https://img.shields.io/badge/protocol-MCP%20Streamable%20HTTP-0284c7?style=flat-square" alt="MCP Streamable HTTP"/>
  <img src="https://img.shields.io/badge/sandbox-Podman%20(network%3Dnone)-7c3aed?style=flat-square" alt="Podman Sandbox"/>
  <img src="https://img.shields.io/badge/memory-SQLite%20KG%20%2B%20ChromaDB-16a34a?style=flat-square" alt="SQLite KG + ChromaDB"/>
  <img src="https://img.shields.io/badge/dashboard-FastAPI-0ea5e9?style=flat-square" alt="FastAPI Dashboard"/>
</p>

```text
Far over the Misty Mountains cold,
To dungeons deep and caverns old,
We must away, ere break of day,
To seek our pale enchanted gold.
```

---

## Table of Contents

- [Why Erebor?](#why-erebor)
- [Architecture](#architecture)
- [Applications & Use Cases](#applications--use-cases)
- [Quick Start](#quick-start)
- [Scaling, Per-Difficulty Routing & Multi-Machine Pools](#scaling-per-difficulty-routing--multi-machine-pools)
- [Web Dashboard](#web-dashboard)
- [Agent Roles, Tools & Skills](#agent-roles-tools--skills)
- [Documentation](#documentation)

---

## Why Erebor?

Most AI research tools run a single prompt or a shallow linear loop that produces unverified summaries. **Erebor operates like a factory for original research**:

- **Grounded DAG-Driven Orchestration:** An independent **orchestrator** decomposes an open question into a dependency DAG (`depends_on`), vets proposed tasks, verifies every deliverable against ground-truth container logs and the Knowledge Graph, and **only expands `verified` findings** (bounded by true DAG depth and `max_decomposition_tasks`).

  <p align="center">
    <img src="assets/DAG_dashboards.png" alt="Erebor Task Dependency DAG" width="900"/>
    <br/>
    <em>Interactive Task Dependency DAG (<code>/dag</code>): layered by depth from roots with state coloring and click-to-inspect sidebar.</em>
  </p>

- **Verified-Only Memory & Knowledge Graph:** Drafts are **never** blindly indexed. Only tasks that pass the orchestrator's verification gate are embedded into ChromaDB (`search_context`) and extracted into the typed SQLite Research Knowledge Graph (`query_graph` — canonical `Symbol`, `Theorem`, `Algorithm`, `Assumption`, `Experiment`, and `Citation` entities with 1-hop typed relations).

  <table>
    <tr>
      <td align="center" width="50%">
        <img src="assets/semantic_search.png" alt="Erebor Semantic Search"/>
        <br/>
        <em>Semantic Search (<code>/memory</code>): query verified ChromaDB chunks with similarity scores and highlighted matches.</em>
      </td>
      <td align="center" width="50%">
        <img src="assets/kg_search.png" alt="Erebor Research Knowledge Graph"/>
        <br/>
        <em>Research Knowledge Graph (<code>/memory?tab=graph</code>): force-directed entity graph with neighborhood isolation and Node Inspector.</em>
      </td>
    </tr>
  </table>

- **Human-in-the-Loop Steering:** Run completely hands-off under `[budget]` caps, or steer live from the web dashboard — inspect the interactive `/dag`, **Requeue**, edit, or reprioritize any task, propose new tasks, or respond to **Awaiting Steering** prompts by asking the orchestrator to generate `N` more tasks or publish immediately.
- **Zero-Shared-Disk, Multi-Machine Scaling:** Scale horizontally on one machine (`erebor agent -n 8`) or across remote machines over Streamable HTTP MCP. Workers automatically stage parent artefacts, recursively upload outputs, inherit custom `.md` skills inline, and route different LLMs by task difficulty (`easy` / `medium` / `hard`).
- **Stateless Podman Sandboxing:** Every agent-generated Python script runs in a fresh, network-isolated **Podman** container (`--network=none`, `--memory=512m`, `--cpus=1`) with parent task artefacts mounted read-only at `/work/parents/task-<pid>` — never on the host.
- **End-to-End Publication Pipeline:** Compiles a structured Markdown **Final Report** (`/report`) and runs a multi-turn, arXiv/DOI citation-audited **Agentic Paper Author** (`/paper` or `erebor paper`).
- **Live Cost, Budget & Run Analytics:** Track real-time token and USD spend against `[budget]` caps, verification pass & 1st-pass rates, throughput (`verified/hr`), productive vs. failed spend, cost breakdowns by model, agent role, and difficulty tier, and slow/stuck task detection on `/usage` and `/analytics`.

  <p align="center">
    <img src="assets/analytics_dashboard.png" alt="Erebor Analytics Dashboard" width="900"/>
    <br/>
    <em>Run Analytics (<code>/analytics</code>): verification pass rates, throughput, cost breakdowns, and difficulty mix.</em>
  </p>

<p align="center">
  <img src="assets/queue_dashboard.png" alt="Erebor Queue Dashboard" width="900"/>
  <br/>
  <em>Queue control room (<code>/</code>): run progress, steering banner, state/difficulty filters, and dependency tracking.</em>
</p>

---

## Architecture

Erebor separates **state**, **orchestration**, and **execution** into three independent processes communicating strictly over **MCP (Streamable HTTP)** — with **zero shared disk** required:

```mermaid
flowchart LR
    subgraph Daemon["erebor daemon (Single Source of Truth, Restartable)"]
        DB[(SQLite WAL<br/>Tasks · DAG · KG · Usage)]
        VS[(ChromaDB<br/>Verified Memory)]
        MCP["MCP Server<br/>:8000/mcp"]
        UI["FastAPI Dashboard<br/>:8080"]
        MCP --- DB
        MCP --- VS
        UI --- DB
        UI --- VS
    end

    Orch["erebor orchestrator<br/>Decompose · Verify · Grounded Expand · Steer"]
    W1["erebor agent -n N<br/>Local & Remote Worker Pools"]
    Pod["Stateless Podman Sandbox<br/>Network-Isolated Python 3.12"]
    CLI["erebor CLI / Browser<br/>status · budget · paper"]

    Orch <-->|MCP HTTP| MCP
    W1 <-->|MCP HTTP| MCP
    W1 -->|execute tool| Pod
    CLI <-->|MCP / HTTP| Daemon
```

| Process | Role | Owns |
| --- | --- | --- |
| **`erebor daemon`** | Central control plane & persistent state | `erebor.db`, `vector_store/`, `artefacts/`, `[budget]`, `[pricing.*]`, `[podman]`, MCP server (`:8000/mcp`), FastAPI dashboard (`:8080`) |
| **`erebor orchestrator`** | Research lead (never spawns workers) | DAG decomposition & grounded expansion, concurrent verification, failure rewrites & DAG rewiring, `[[agent_types]]` definitions |
| **`erebor agent [-n N]`** | Horizontally scalable execution workers | Claiming dependency-ready tasks, per-difficulty LLM routing, native tool loops, Podman execution, MCP artefact staging/upload |

---

## Applications & Use Cases

Erebor is designed for deep, multi-step discovery where **ideas must be formulated, stress-tested, and verified** rather than merely summarized:

| Domain | What Erebor Builds | Example `problem.toml` Prompt |
| --- | --- | --- |
| **Algorithmic R&D & Heuristics** | Invents new algorithms, derives complexity bounds, implements proposed methods alongside classical baselines in Python, and runs head-to-head quantitative benchmarks & ablations. | *"Design a sub-quadratic streaming algorithm for approximate graph triangle counting under edge deletions, and benchmark its variance against reservoir sampling."* |
| **Open Mathematical & Symbolic Research** | Preserves exact open hypotheses, formulates obstruction invariants or lifting algorithms, builds exact-arithmetic symbolic engines (`fractions`, `sympy`), and audits proofs for counterexamples. | *"Investigate exact infinitesimal cycle-lifting and obstruction algorithms over truncated Artin rings, and test candidate invariants on concrete families."* |
| **Systems, Protocols & Security Design** | Proposes novel scheduling, consensus, or routing protocols; simulates adversarial workloads and edge cases in sandboxed Python; produces failure-mode matrices and trade-off analyses. | *"Design a contention-aware lease-renewal and work-stealing protocol for heterogeneous LLM agent pools, and simulate tail latency under bursty 30% worker failure."* |
| **Combinatorial Optimization & Counterexample Search** | Formulates conjectures, writes exact solvers/enumerators to hunt for small counterexamples or extremal constructions, and certifies results with reproducible scripts and verbatim `stdout`. | *"Search for tighter upper bounds and small-graph counterexamples to edge-coloring conjectures on 4-regular planar graphs using exact backtracking."* |
| **Quantitative & Empirical Synthesis** | Pulls structured claims from arXiv/CrossRef/web sources (`fetch_arxiv` full-text HTML/PDF), normalizes hypotheses into comparison matrices, flags contradictions in the KG, and compiles a verified paper. | *"Compare sample complexity and inductive biases of state-space models versus linear attention on long-range algorithmic reasoning tasks."* |

---

## Quick Start

### 1. Install

Requires **Python 3.11+** and (for `code`/`planner` sandboxed execution) **Podman**.

```bash
git clone https://github.com/<your-org>/erebor.git
cd erebor
python -m venv .venv && . .venv/bin/activate
pip install -e '.[dev]'
```

> **Optional Scientific Python Sandbox Image:** Give `code` and `planner` agents `numpy`, `scipy`, `sympy`, `pandas`, `networkx`, `scikit-learn`, and `matplotlib` inside Podman:
> ```bash
> podman build -t erebor-sandbox:latest -f Containerfile.sandbox .
> ```
> Then set `code = "erebor-sandbox:latest"` under `[podman.images]` in `erebor.toml`.

### 2. Initialize a Run Directory

Erebor resolves runtime state (`erebor.db`, `vector_store/`, `artefacts/`, logs) relative to each process's working directory (`cwd`), keeping each research run cleanly isolated:

```bash
mkdir -p my_run/configs my_run/queue my_run/agents/orchestrator my_run/agents/workers
cp configs/erebor.toml configs/orchestrator.toml configs/agent.toml my_run/configs/
printf 'question = "Your open research question here"\n' > my_run/configs/problem.toml
```

Edit `my_run/configs/erebor.toml`, `orchestrator.toml`, and `agent.toml` to configure your OpenAI-compatible `base_url`, `model`, and `api_key` (in `erebor.toml`, `[embeddings].api_key` automatically falls back to `[llm].api_key` if left blank).

### 3. Launch the Three Processes

Open three terminals inside `my_run/`:

```bash
# Terminal 1 — Daemon (state, MCP server, FastAPI dashboard)
cd my_run/queue
erebor daemon --config ../configs/erebor.toml --problem ../configs/problem.toml

# Terminal 2 — Orchestrator (research lead)
cd my_run/agents/orchestrator
erebor orchestrator --config ../../configs/orchestrator.toml

# Terminal 3 — Worker pool (4 parallel workers; scale up or add remote machines anytime)
cd my_run/agents/workers
erebor agent -n 4 --config ../../configs/agent.toml
```

### 4. Monitor, Steer & Publish

Open the live dashboard at **`http://127.0.0.1:8080`**, or control the run from the CLI:

```bash
erebor status          # Run status, token/USD spend, state & difficulty counts, task list
erebor budget          # Global and per-model token usage and cost breakdown
erebor agents          # Registered orchestrator and worker harnesses with live status
erebor publish         # Build the final Markdown report from verified tasks
erebor paper           # Run the agentic paper author to compile a citation-audited paper
erebor end             # Gracefully stop the active run
```

---

## Scaling, Per-Difficulty Routing & Multi-Machine Pools

### Route Models by Task Difficulty (`agent.toml`)

Use fast, inexpensive models for `easy` foundational tasks and stronger reasoning models for `hard` proofs and benchmarks — omitted fields inherit from `[llm]`:

```toml
[llm]
api_key = "sk-..."
base_url = "https://api.openai.com/v1"
model = "gpt-4o-mini"
timeout = 180
max_output_tokens = 16384

[llm.easy]
model = "gpt-4o-mini"
reasoning_effort = "low"

[llm.hard]
model = "gpt-4o"
max_output_tokens = 32768
reasoning_effort = "medium"
```

### Specialize Local & Remote Worker Pools

Bind `[mcp].host = "0.0.0.0"` in `erebor.toml`, point remote workers at `daemon_endpoint = "http://<daemon-host>:8000/mcp"`, and pin pools by role or difficulty:

```bash
# Heavy compute / Podman box handles medium & hard code/planner tasks
erebor agent -n 4 --config agent.toml --name gpu-box --types code,planner --difficulties medium,hard

# Lightweight machine (no Podman needed) handles research & review tasks
erebor agent -n 4 --config agent.toml --name laptop --types research,reviewer --difficulties easy
```

Workers automatically inherit `[podman]`, `[pricing.*]`, and `[[agent_types]]` (including inline custom `.md` skill contents) from the daemon, stage parent artefacts over MCP, and recursively upload new outputs back to the daemon.

---

## Web Dashboard

Served by the daemon at `http://127.0.0.1:8080` (dark/light theme, configurable auto-refresh):

| Route | Capabilities |
| --- | --- |
| **`/` Queue** | Run progress bar, right-hand **Controls** panel (**Start** / **Pause** / **Stop** / **Publish Report**), **Awaiting Steering** controls, clickable state/difficulty sidebar, search (`#id`/title/desc), filters, `+ Propose Task` drawer, and `Blocked by` links |
| **`/dag` DAG** | Interactive layered `<canvas>` dependency graph (depth from roots, state-colored nodes, directed `depends_on` edges, pan/zoom/fit, click-to-inspect sidebar) |
| **`/task/{id}`** | Full deliverable with copy button, **Manage Task** drawer (priority, description, **Requeue Task**, End), per-task cost, live SSE **Activity** & **Transcript** streams, review history, and artefact viewer/downloader |
| **`/agents`** | Live worker KPI strip, active task leases, elapsed/countdown timers, per-task token/cost burn, and mini activity feeds |
| **`/orchestrator`** | Liveness badge (`active` / `stuck`), heartbeat age, current action, and live polling activity log |
| **`/memory`** | **Semantic Search** over verified ChromaDB chunks + interactive force-directed **Research Knowledge Graph** with neighborhood isolation and Node Inspector |
| **`/report` (Report & Paper)** | Unified tab with **Final Report** (`/report`) and **Research Paper** (`/paper`) sub-tabs, Markdown downloads, and live background paper generation |
| **`/analytics`** | Unified usage & run analytics: token/USD `[budget]` cap gauges, cost share by model/agent/difficulty, verification pass & 1st-pass rates, throughput, slow-task detector, per-model/per-task spend, and recent retries/issues (`/usage` redirects here) |

---

## Agent Roles, Tools & Skills

- **Built-in roles (`orchestrator.toml`):** `research`, `planner`, `code`, `reviewer`, `extraction`, `editor`, `synthesis` (fully customizable via `[[agent_types]]`).
- **Universal memory tools (always available):** `query_graph` (verified SQLite KG) and `search_context` (verified ChromaDB chunks).
- **Gated built-in tools:** `arxiv_search`, `fetch_arxiv` (ar5iv HTML with `pypdf`/`pdftotext` PDF fallback), `web_search` (DuckDuckGo + Bing fallback), `execute` (Podman), `read`, `write`, plus zero-code custom REST tools under `[tools.<name>]` in `agent.toml`.
- **Reusable prompt skills (`skills = [...]`):** `prior_context_check`, `proof_sanity_check`, `exact_theorem_verification`, `code_rigor_check`, `adversarial_boundary_audit`, or any custom `.md` file path (synced inline to remote workers).

---

## Documentation

| Guide | What It Covers |
| --- | --- |
| **[Daemon Guide](docs/daemon.md)** | `erebor.toml` architecture, run directory layout, SQLite state machine, crash recovery, and CLI control commands. |
| **[Orchestrator Guide](docs/orchestrator.md)** | Research-lead philosophy, `orchestrator.toml` & `[[agent_types]]`, grounded DAG expansion & depth caps, KG-grounded verification, failure rewrites, `--reset-running`, and human-in-the-loop steering. |
| **[Worker Guide](docs/workers.md)** | Scaling local (`-n N`) and remote workers, `agent.toml`, per-difficulty LLM routing, role/difficulty-pinned pools, built-in & custom HTTP tools, reusable skills, runtime guardrails, and Podman sandboxing. |
| **[Configuration & Recipes](docs/configuration.md)** | Unified reference for `erebor.toml`, `orchestrator.toml`, `agent.toml`, and `problem.toml`, config syncing rules, and provider recipes (OpenAI, OpenRouter, local vLLM/Ollama). |
| **[Dashboard & Steering](docs/dashboard.md)** | Walkthrough of every dashboard view (`/`, `/dag`, `/task/{id}`, `/agents`, `/memory`, `/analytics`, `/paper`) and live human-in-the-loop steering workflows. |
| **[Reports & Paper Author](docs/paper.md)** | `erebor publish` vs. `erebor paper`, the 4-stage agentic paper loop, KG/ChromaDB grounding, and arXiv/DOI citation auditing. |
| **[Memory & Knowledge Graph](docs/memory.md)** | Verified-only semantic memory (ChromaDB), typed KG ontology, ranked OR-matching, and node provenance preservation. |
| **[Multi-Machine Deployment](docs/deployment.md)** | Zero-shared-disk remote worker pools over LAN/VPN/Tailscale, recursive MCP artefact staging, inline skill syncing, and safe restarts. |
| **[MCP Protocol Reference](docs/mcp-api.md)** | Complete reference for all Streamable HTTP MCP tools, `erebor://*` resources, and Python client usage. |
| **[Developer Guide](docs/developer.md)** | Development setup, running `pytest`, codebase layout, state-machine & TOML conventions, and extending Erebor with custom tools and skills. |
