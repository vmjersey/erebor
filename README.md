<p align="center">
  <img src="assets/erebor-logo.svg" alt="Erebor Automated Research Factory" width="680"/>
</p>

<p align="center">
  <strong>An autonomous, multi-agent research factory</strong><br/>
  Decompose research problems into verified task DAGs, run sandboxed experiments, and compile citation-audited research papers.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.11%2B-blue?style=flat-square" alt="Python 3.11+"/>
  <img src="https://img.shields.io/badge/protocol-MCP%20Streamable%20HTTP-0284c7?style=flat-square" alt="MCP Streamable HTTP"/>
  <img src="https://img.shields.io/badge/sandbox-Podman%20-7c3aed?style=flat-square" alt="Podman Sandbox"/>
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
- [Documentation](#documentation)

---

## Why Erebor?

Most AI research tools run a single prompt or a shallow linear loop that produces unverified summaries. **Erebor operates like a factory for original research**:

- **Grounded DAG-Driven Orchestration** ([Orchestrator Guide](docs/orchestrator.md)): An independent **orchestrator**:
  - Decomposes a research goal into a dependency DAG in the shared queue.
  - Manages queue progression, vets proposed tasks, and verifies every agent-completed task.
  - Expands only verified findings, bounded by true DAG depth.
  <p align="center">
    <img src="assets/DAG_dashboards.png" alt="Erebor Task Dependency DAG" width="900"/>
    <br/>
    <em>Interactive Task Dependency DAG</em>
  </p>

- **Verified-Only Memory & Knowledge Graph** ([Memory & KG Guide](docs/memory.md)): Verified tasks are:
  - Stored in a shared SQLite database.
  - Embedded into ChromaDB (`search_context`).
  - Extracted into canonical entities and typed relations in the Research Knowledge Graph (`query_graph`).
  <table>
    <tr>
      <td align="center" width="50%">
        <img src="assets/semantic_search.png" alt="Erebor Semantic Search"/>
        <br/>
        <em>Semantic Search</em>
      </td>
      <td align="center" width="50%">
        <img src="assets/kg_search.png" alt="Erebor Research Knowledge Graph"/>
        <br/>
        <em>Research Knowledge Graph</em>
      </td>
    </tr>
  </table>

- **Human-in-the-Loop Steering** ([Dashboard & Steering](docs/dashboard.md)): Run completely hands-off under `[budget]` caps, or steer live from the web dashboard, **Requeue**, edit, or propose new tasks, and pause/resume on demand.
- **Horizontal & Multi-Machine Scaling** ([Worker Guide](docs/workers.md), [Multi-Machine Deployment](docs/deployment.md)):
  - Scale horizontally on one machine (`erebor agent -n 8`) or across remote machines over Streamable HTTP MCP with zero shared disk.
  - Route different LLMs by task difficulty (`easy` / `medium` / `hard`), specialize worker pools by role, and extend agents with custom HTTP tools and `.md` skills.
- **Stateless Podman Sandboxing** ([Worker Guide](docs/workers.md)): All agent-generated code runs in a fresh, network-isolated **Podman** container (`--network=none`) with parent task artefacts mounted read-only — never on the host.
- **End-to-End Publication Pipeline** ([Reports & Paper Author](docs/paper.md)): Compiles a structured Markdown **Final Report** and runs a multi-turn.
- **Live Cost, Budget & Analytics** ([Dashboard & Steering](docs/dashboard.md)): Track real-time token and USD spend against budget caps, verification pass & 1st-pass rates, throughput, cost breakdowns by model/role/difficulty, and slow/stuck task detection.

  <p align="center">
    <img src="assets/analytics_dashboard.png" alt="Erebor Analytics Dashboard" width="900"/>
    <br/>
    <em>Analytics</em>
  </p>

- **Priority Task Queue & Live Control Room** ([Task Queue & Scheduling](docs/queue.md)):
  - Dependency-aware scheduling with priority ordering.
  - Automatic lease recovery if a worker disconnects, plus **Start / Pause / Stop / Publish Report** controls.

  <p align="center">
    <img src="assets/queue_dashboard.png" alt="Erebor Queue Dashboard" width="900"/>
    <br/>
    <em>Queue control room</em>
  </p>

---

## Architecture

Erebor separates **state**, **orchestration**, and **execution** into three independent processes communicating strictly over **MCP (Streamable HTTP)** — with **zero shared disk** required (see [MCP Protocol Reference](docs/mcp-api.md)):

<p align="center">
  <img src="assets/architecture.svg" alt="Erebor Architecture: Daemon, Orchestrator, Workers, and Podman Sandbox" width="900"/>
</p>

| Process | Role | Owns | Guide |
| --- | --- | --- | --- |
| **`erebor daemon`** | Central control plane | SQLite queue & KG, ChromaDB, artefacts, budget, MCP server (`:8000/mcp`), FastAPI dashboard (`:8080`) | [Daemon Guide](docs/daemon.md) |
| **`erebor orchestrator`** | Research lead | Decomposes research questions, manages the queue, verifies completed tasks, rewrites failed tasks | [Orchestrator Guide](docs/orchestrator.md) |
| **`erebor agent`** | Research workers | Claims tasks, routes to per-difficulty LLMs, runs tools & Podman sandbox, uploads artefacts | [Worker Guide](docs/workers.md) |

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

Officially supported on **Linux** with **Python 3.11+** and **Podman** (Docker is untested/community-supported). Designed to run autonomously end-to-end with optional human-in-the-loop steering from the dashboard whenever needed.

### 1. Install

```bash
git clone https://github.com/<your-org>/erebor.git
cd erebor
python -m venv .venv && . .venv/bin/activate
pip install .
# Or with uv: uv venv && . .venv/bin/activate && uv pip install .
```

*(For development or editable installs, see [Developer Guide](docs/developer.md). Optional: build the scientific Python sandbox image with `podman build -t localhost/erebor-sandbox:latest -f Containerfile.sandbox .` — always use fully-qualified image names like `docker.io/library/python:3.12-slim` or `localhost/erebor-sandbox:latest` in `erebor.toml`; see [Worker Guide](docs/workers.md).)*

### 2. Initialize a Run Directory

```bash
mkdir -p my_run/configs my_run/queue my_run/agents/orchestrator my_run/agents/workers
cp configs/erebor.toml configs/orchestrator.toml configs/agent.toml my_run/configs/
printf 'question = "Your open research question here"\n' > my_run/configs/problem.toml
```

Edit `my_run/configs/*.toml` with your OpenAI-compatible `base_url`, `model`, and `api_key`. For multi-run setups with a shared `prompts/` & `skills/` library, external MCP servers (recommended primary literature workflow, e.g. `arxiv-mcp-server`), custom `ca_file` bundles, and recommended model tiers, see [Configuration & Recipes](docs/configuration.md).

### 3. Launch the Three Processes

```bash
# Terminal 1 — Daemon (state, MCP server, FastAPI dashboard)
cd my_run/queue
erebor daemon --config ../configs/erebor.toml --problem ../configs/problem.toml

# Terminal 2 — Orchestrator (research lead)
cd my_run/agents/orchestrator
erebor orchestrator --config ../../configs/orchestrator.toml

# Terminal 3 — Worker pool (scale -n N or add remote machines anytime)
cd my_run/agents/workers
erebor agent -n 4 --config ../../configs/agent.toml
```

### 4. Monitor, Steer & Publish

Open the live dashboard at **`http://127.0.0.1:8080`** ([Dashboard & Steering](docs/dashboard.md)), or use the CLI:

```bash
erebor status          # Run status, spend, state & difficulty counts, task list
erebor budget          # Global and per-model token usage and cost breakdown
erebor agents          # Registered orchestrator and worker harnesses
erebor prompts         # Inspect or export (`--export all`) editable prompts/ templates
erebor skills          # List or export (`--export all`) skills/<name>/SKILL.md templates
erebor publish         # Compile the final Markdown report from verified tasks
erebor paper           # Run the agentic paper author to compile a structured, citation-audited research draft
erebor end             # Gracefully stop the active run
```

---

## Documentation

| Guide | What It Covers |
| --- | --- |
| **[Worked Walkthrough](docs/walkthrough.md)** | End-to-end synthetic example tracing `problem.toml` → DAG decomposition → on-demand skills & Podman execution → verification & KG → `paper.md`. |
| **[Daemon Guide](docs/daemon.md)** | `erebor.toml` architecture, run directory layout, SQLite state machine, crash recovery, and CLI control commands. |
| **[Task Queue & Scheduling](docs/queue.md)** | Priority DAG queue, task state machine, dependency gating, lease TTL & crash recovery, soft-pause lifecycle, and requeue/escalation semantics. |
| **[Orchestrator Guide](docs/orchestrator.md)** | Research-lead philosophy, `orchestrator.toml` & `[[agent_types]]`, grounded DAG expansion & depth caps, KG-grounded verification, failure rewrites, `--reset-running`, and human-in-the-loop steering. |
| **[Worker Guide](docs/workers.md)** | Scaling local (`-n N`) and remote workers, `agent.toml`, per-difficulty LLM routing, role/difficulty-pinned pools, built-in & custom HTTP tools, reusable skills, runtime guardrails, and Podman sandboxing. |
| **[Configuration & Recipes](docs/configuration.md)** | Unified reference for `erebor.toml`, `orchestrator.toml`, `agent.toml`, and `problem.toml`, config syncing rules, and provider recipes (OpenAI, OpenRouter, local vLLM/Ollama). |
| **[Dashboard & Steering](docs/dashboard.md)** | Walkthrough of every dashboard view (`/`, `/dag`, `/task/{id}`, `/agents`, `/memory`, `/report`, `/paper`, `/analytics`) and live human-in-the-loop steering workflows. |
| **[Reports & Paper Author](docs/paper.md)** | `erebor publish` vs. `erebor paper`, the 4-stage agentic paper loop, KG/ChromaDB grounding, and arXiv/DOI citation auditing. |
| **[Memory & Knowledge Graph](docs/memory.md)** | Verified-only semantic memory (ChromaDB), typed KG ontology, canonical normalization, ranked OR-matching, and node provenance preservation. |
| **[Multi-Machine Deployment](docs/deployment.md)** | Zero-shared-disk remote worker pools over LAN/VPN/Tailscale, recursive MCP artefact staging, inline skill syncing, and safe restarts. |
| **[MCP Protocol Reference](docs/mcp-api.md)** | Complete reference for all Streamable HTTP MCP tools, `erebor://*` resources, and Python client usage. |
| **[Developer Guide](docs/developer.md)** | Development setup, running `pytest`, codebase layout, state-machine & TOML conventions, and extending Erebor with custom tools and skills. |

---

## Status, Contributing & License

- **Why Erebor?** Combines **verified-only DAG + Knowledge Graph memory**, **Podman-enforced sandboxed execution**, and a **multi-machine MCP swarm architecture** so autonomous runs produce reproducible, citation-checked results.
- **Status:** Active pre-1.0 development (`v0.2.4`), Linux-first, with a self-contained `pytest` suite (`269` tests) requiring no external APIs or Podman.
- **Contributing:** Issues and pull requests are welcome! See the **[Developer Guide](docs/developer.md)** for editable setup (`pip install -e '.[dev]'`), architecture conventions, and running `pytest`.
- **License:** [MIT License](LICENSE).
