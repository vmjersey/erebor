<p align="center">
  <img src="assets/erebor-logo.svg" alt="Erebor Automated Research Factory" width="680"/>
</p>

<p align="center">
  <strong>An autonomous, multi-agent research factory built on MCP, SQLite, ChromaDB, and Podman.</strong><br/>
  Decompose open research questions into verified task DAGs and compile publication-grade research papers.
</p>

```bash
Far over the Misty Mountains cold,
To dungeons deep and caverns old,
We must away, ere break of day,
To seek our pale enchanted gold.
```

## Table of Contents

- [Why Erebor?](#why-erebor)
- [Applications & Use Cases](#applications--use-cases)
- [How It Works (Architecture)](#how-it-works-architecture)
- [Quick Start](#quick-start)
- [Web Dashboard, Memory & Paper Generation](#web-dashboard-memory--paper-generation)
- [Documentation](#documentation)
- [Development](#development)

---

## Why Erebor?

Most AI research tools run a single prompt or a shallow linear loop that produces unverified summaries. **Erebor operates like a factory for original research**:

- **DAG-Driven Research Lead:** An independent **orchestrator** decomposes an open question into a dependency graph (`depends_on`), vets proposed work, verifies deliverables before they enter shared memory, escalates or rewrites failed tasks, and can stop early once the question is answered.
- **Verified-Only Memory & Knowledge Graph:** Completed outputs are **never** blindly indexed. Only tasks that pass the orchestrator's verification gate are embedded into ChromaDB (`search_context`) and extracted into the SQLite Research Knowledge Graph (`query_graph`), keeping canonical symbols, theorems, assumptions, algorithms, and citations free of hallucinated drafts.
- **Zero-Shared-Disk, Multi-Machine Scaling:** Scale horizontally on one machine (`erebor agent -n 8`) or across remote machines over Streamable HTTP MCP. Run specialized worker pools pinned by role (`--types`) or difficulty (`--difficulties`), with automatic per-task artefact sync over MCP.
- **Stateless Podman Sandboxing:** Every agent-generated script runs in a fresh, network-isolated **Podman** container — never on the host.
- **End-to-End Publication Artifacts:** Produces both a structured Markdown **Final Report** and an agentically drafted, citation-audited **Research Paper** (`/paper` or `erebor paper`).

---

## Applications & Use Cases

Erebor is built for deep, multi-step discovery where **ideas must be formulated, stress-tested, and verified** rather than merely summarized:

| Domain | What Erebor Builds | Example `problem.toml` Prompt |
| --- | --- | --- |
| **Algorithmic R&D & Heuristics** | Invents new algorithms, derives complexity bounds, implements proposed methods alongside classical baselines in Python, and runs head-to-head quantitative benchmarks & ablations. | *"Design a sub-quadratic streaming algorithm for approximate graph triangle counting under edge deletions, and benchmark its variance against reservoir sampling."* |
| **Open Mathematical & Symbolic Research** | Preserves the exact non-trivial open conjecture, formulates new obstruction invariants or lifting algorithms, builds exact-arithmetic symbolic engines (`fractions.Fraction`, truncated polynomial/Artin rings, Picard–Fuchs operators), and audits proofs for classical strawman traps. | *"Investigate the Variational Hodge Conjecture: design and implement exact infinitesimal cycle-lifting and Gauss–Manin obstruction algorithms over truncated Artin rings."* |
| **Systems, Protocols & Security Design** | Proposes novel scheduling, consensus, or routing protocols; simulates adversarial workloads and edge cases in sandboxed Python; produces failure-mode matrices and trade-off analyses. | *"Design a contention-aware lease-renewal and work-stealing protocol for heterogeneous LLM agent pools, and simulate tail latency under bursty 30% worker failure."* |
| **Combinatorial Optimization & Counterexample Search** | Formulates conjectures, writes exact solvers/enumerators to hunt for small counterexamples or extremal constructions, and certifies results with reproducible scripts and `stdout`. | *"Search for tighter upper bounds and small-graph counterexamples to edge-coloring conjectures on 4-regular planar graphs using exact backtracking."* |
| **Quantitative & Empirical Synthesis** | Pulls structured claims from arXiv/CrossRef/web sources, normalizes hypotheses into comparison matrices, flags contradictory assumptions, and compiles a verified synthesis paper. | *"Compare sample complexity and inductive biases of state-space models versus linear attention on long-range algorithmic reasoning tasks."* |

> **Tip:** Specialist agent roles (`research`, `planner`, `code`, `reviewer`, `extraction`, `editor`) are defined in `orchestrator.toml` and synced automatically to workers, while each worker pool's `agent.toml` can route different LLMs by task difficulty (`easy` / `medium` / `hard`) or specialize by role. See the [Worker Guide](docs/workers.md).

---

## How It Works (Architecture)

Erebor separates **state**, **orchestration**, and **execution** into three independent processes communicating strictly over **MCP (Streamable HTTP)** — with **zero shared disk** required between them:

```mermaid
flowchart LR
    subgraph Daemon["erebor daemon (One per Run, Restartable)"]
        DB[(SQLite<br/>Tasks · DAG · KG · Usage)]
        VS[(ChromaDB<br/>Verified Memory)]
        MCP["MCP Server<br/>:8000/mcp"]
        UI["FastAPI Dashboard<br/>:8080"]
        MCP --- DB
        MCP --- VS
        UI --- DB
        UI --- VS
    end

    Orch["erebor orchestrator<br/>Research Lead: Decompose · Verify · Expand · Stop"]
    W1["erebor agent -n N<br/>Local & Remote Worker Pools"]
    Pod["Stateless Podman Sandbox<br/>Network-Isolated Python 3.12"]
    CLI["erebor CLI / Browser<br/>status · budget · paper"]

    Orch <-->|MCP HTTP| MCP
    W1 <-->|MCP HTTP| MCP
    W1 -->|execute tool| Pod
    CLI <-->|MCP / HTTP| Daemon
```

1. **Daemon (`erebor daemon`):** The single source of truth for a run. Hosts the SQLite state machine and Research Knowledge Graph, ChromaDB verified semantic memory, token/cost budget enforcement, MCP Streamable HTTP server, and FastAPI web dashboard. → **[Daemon Guide](docs/daemon.md)**
2. **Orchestrator (`erebor orchestrator`):** Acts as a pragmatic research lead. Decomposes `problem.toml` into an initial DAG, publishes `[[agent_types]]` to the daemon, vets proposed work, verifies completed outputs (using the verified Knowledge Graph), rewrites or escalates failed tasks, stops early when the question is answered, and publishes the final report. *It never spawns worker processes.* → **[Orchestrator Guide](docs/orchestrator.md)**
3. **Worker Agents (`erebor agent -n N`):** Independent local or remote worker processes that claim dependency-ready tasks, stage verified parent artefacts over MCP, run native LLM tool loops (`search_context`, `query_graph`, `arxiv_search`, `fetch_arxiv`, `web_search`, `execute`, `read`, `write`, custom HTTP tools), and upload deliverables back to the daemon. → **[Worker Guide](docs/workers.md)**

---

## Quick Start

### 1. Install

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e '.[dev]'
```

> **Optional sandbox image:** To give `code` agents scientific Python packages (`numpy`, `scipy`, `sympy`, `pandas`, `matplotlib`, etc.) inside Podman, build `Containerfile.sandbox`. See [Podman Sandboxing](docs/workers.md#podman-sandboxing-srcereborpodman_runnerpy).

### 2. Set Up a Run Directory

Erebor uses a **3-file config split** (`erebor.toml`, `orchestrator.toml`, `agent.toml`) and a clean **multi-folder run layout** so the daemon, orchestrator, and workers each keep their own working directory, logs, and local state:

```bash
mkdir -p my_run/configs my_run/queue my_run/agents/orchestrator my_run/agents/workers
cp configs/erebor.toml configs/orchestrator.toml configs/agent.toml my_run/configs/
printf 'question = "Your research question here"\n' > my_run/configs/problem.toml
```

Edit `my_run/configs/erebor.toml`, `orchestrator.toml`, and `agent.toml` to set your LLM `base_url`, `model`, and `api_key`.

### 3. Launch the Three Processes

Open three terminals from inside `my_run/`:

```bash
# Terminal 1 — Daemon (state, MCP server, dashboard)
cd my_run/queue
erebor daemon --config ../configs/erebor.toml

# Terminal 2 — Orchestrator (research lead)
cd my_run/agents/orchestrator
erebor orchestrator --config ../../configs/orchestrator.toml --problem ../../configs/problem.toml

# Terminal 3 — Worker pool (4 parallel workers; add more on this or other machines anytime)
cd my_run/agents/workers
erebor agent -n 4 --config ../../configs/agent.toml
```

### 4. Monitor & Publish

Open the live dashboard at **`http://127.0.0.1:8080`**, or use the CLI from any terminal:

```bash
erebor status          # Run summary, task states, and DAG counts
erebor budget          # Spend, token usage, and remaining cap
erebor agents          # Live registered workers and heartbeats
erebor paper           # Draft a publication-ready research paper from verified results
erebor end             # Gracefully stop the run
```

For full CLI flags, remote worker setup, and tuning options, see the [Documentation](#documentation) below.

---

## Web Dashboard, Memory & Paper Generation

The daemon serves a built-in FastAPI dashboard at `http://127.0.0.1:8080`:

- **Queue & DAG (`/`, `/dag`, `/task/{id}`):** Inspect task dependencies, live progress, full deliverables, artefacts, and manage tasks directly (requeue, edit, or cancel) for hands-on steering.
- **Live Workers (`/agents`):** Monitor active worker pools, assigned roles, difficulty filters, current tasks, and heartbeats.
- **Verified Memory Explorer (`/memory`):** Query verified ChromaDB chunks semantically and explore the interactive **Research Knowledge Graph** (canonical symbols, theorems, assumptions, algorithms, citations, and typed relations).
- **Analytics & Budget (`/analytics`, `/usage`):** Track cost/token burn against budget caps, verification pass rates, and per-role performance.
- **Report & Paper (`/report`, `/paper`):** View the orchestrator's compiled Markdown report or trigger the agentic paper author (`erebor paper`) to produce a cohesive, citation-checked academic manuscript.

See [FastAPI Web Dashboard](docs/daemon.md#fastapi-web-dashboard-httphostport) for details.

---

## Documentation

| Guide | What It Covers |
| --- | --- |
| **[Daemon Guide](docs/daemon.md)** | `erebor.toml` reference, run directory layout, SQLite state machine, verified ChromaDB & Knowledge Graph storage, crash recovery, MCP resources/tools, CLI control subcommands, and the FastAPI dashboard. |
| **[Orchestrator Guide](docs/orchestrator.md)** | Research-lead philosophy (hands-off vs. human-in-the-loop), `orchestrator.toml` & `[[agent_types]]`, DAG decomposition & expansion, KG-grounded verification gate, failure rewrites & DAG rewiring, and autonomous early stopping. |
| **[Worker Guide](docs/workers.md)** | Scaling local (`-n N`) and multi-machine remote workers, `agent.toml`, per-difficulty LLM routing (`[llm.easy]`/`medium`/`hard`), role- & difficulty-pinned pools (`--types`, `--difficulties`), built-in & custom HTTP tools, reusable skills, and stateless Podman sandboxing. |
| **[AGENTS.md](AGENTS.md)** | Contributor & coding-agent reference: repository conventions, TOML scoping gotchas, entrypoints, and `src/erebor/` module layout. |

---

## Development

Run the test suite inside the virtual environment:

```bash
pytest
```

All unit and integration tests spin up local `127.0.0.1` servers with faked LLM/embedding clients and require no external services or Podman. See [AGENTS.md](AGENTS.md) for codebase layout and development conventions.
