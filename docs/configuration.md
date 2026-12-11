# Configuration Reference & Provider Recipes

Erebor uses a **3-file config split** (`erebor.toml`, `orchestrator.toml`, `agent.toml`) plus a minimal `problem.toml` per run. Settings are owned by one process and automatically synced over MCP so you never duplicate `[podman]`, `[pricing.*]`, `[budget]`, or `[[agent_types]]`.

> **Critical TOML Scoping Rule**
> All root-level scalar keys (`sqlite_path`, `daemon_endpoint`, `max_requeues`, `max_decomposition_per_call`, etc.) **must appear above** any `[section]` header. Placing a scalar key below `[llm]` or `[mcp]` nests it inside that section where the loader will ignore it.

---

## Config Ownership & Syncing

```mermaid
flowchart LR
    E["erebor.toml<br/>(Daemon)"] -- "syncs [podman], [pricing.*],<br/>[budget], max_requeues" --> O["orchestrator.toml<br/>(Orchestrator)"]
    O -- "publishes [[agent_types]],<br/>[prompts], wired & on-demand skills" --> E
    E -- "syncs [podman], [pricing.*],<br/>[[agent_types]] + skills/prompts" --> A["agent.toml<br/>(Workers)"]
```

| Setting | Authoritative File | Synced To | Local Override Allowed? |
| --- | --- | --- | --- |
| `[budget]` (`max_tokens`, `max_money`) | `erebor.toml` | Orchestrator (read-only awareness) | No (daemon is single source of truth) |
| `[pricing.*]` | `erebor.toml` | Orchestrator & Workers | Yes (local pricing wins) |
| `[podman]` & `[podman.images]` | `erebor.toml` | Workers | Yes (local `agent.toml` wins) |
| `max_requeues` | `erebor.toml` | Orchestrator | Yes (if set in `orchestrator.toml`) |
| `[[agent_types]]`, `[tools.*]`, `[prompts]`, `[skills]` | `orchestrator.toml` | Daemon → Workers | No (orchestrator is single source of truth) |
| `[llm.easy]` / `medium` / `hard` | `agent.toml` | Worker-local only | Per worker pool |

### Path Resolution & Environment Variables

- **Runtime paths** (`sqlite_path`, `artefacts_path`, `[vector_db].path`, `[logging].file`, `[logging].audit_path`) resolve **relative to each process's current working directory (`cwd`)**, not the directory containing the `.toml` file.
- **Env overrides:**
  - `EREBOR_CONFIG` — default `--config` for `erebor daemon` and CLI control commands (`status`, `budget`, `agents`, `publish`, `paper`, `end`).
  - `EREBOR_ORCHESTRATOR_CONFIG` — default `--config` for `erebor orchestrator` (falls back to `./orchestrator.toml`, then `EREBOR_CONFIG`).
  - `EREBOR_AGENT_CONFIG` — default `--config` for `erebor agent`.
  - `EREBOR_MCP_API_KEY` — optional fallback API key for `[mcp].api_key` (daemon) and `daemon_api_key` (orchestrator/workers) when omitted from TOML.

---

## 1. `problem.toml`

Passed to `erebor daemon --problem path/to/problem.toml` to arm a new run (ignored if the run is already `running`):

```toml
question = "Design a sub-quadratic streaming algorithm for approximate graph triangle counting under edge deletions, and benchmark its variance against reservoir sampling."
```

**Tips for effective `problem.toml` questions:**
- **Name concrete metrics and baselines** (e.g. relative error vs. Count-Min Sketch, node expansions vs. BFS oracle) so `code` and `reviewer` agents have an objective target.
- **Specify scope and constraints** (e.g. deterministic Python function signature, memory budget, asymptotic complexity target) instead of open-ended "solve X" prompts.
- **Keep `question = "..."` at the root level** above any `[section]` headers — `erebor daemon` validates this strictly before starting.

---

## 2. `erebor.toml` (Daemon)

Sample: [`configs/erebor.toml`](../configs/erebor.toml).

| Key | Default | Description |
| --- | --- | --- |
| `sqlite_path` | `"erebor.db"` | SQLite WAL database path (relative to `cwd`) |
| `artefacts_path` | `"artefacts"` | Root directory for `artefacts/task-<id>/` |
| `lease_ttl_seconds` | `240.0` | Seconds before an unrenewed `running` lease expires |
| `orchestrator_stale_seconds` | `60.0` | Heartbeat age before `/orchestrator` flags it `stuck` |
| `max_requeues` | `3` | Max retries per task before failing & rewriting (`0` = unlimited) |
| `[vector_db].path` | `"vector_store"` | Embedded ChromaDB directory |
| `[vector_db].chunk_chars` | `1500` | Max characters per verified chunk |
| `[vector_db].chunk_overlap` | `200` | Character overlap between consecutive chunks |
| `[vector_db].max_distance` | `0.75` | Default cosine distance cutoff for `search_context` |
| `[llm]` | `gpt-4o-mini` | Powers KG extraction on `verify_task` and agentic paper generation (`/paper`); supports `max_input_tokens` (default `128000`, `0` = unlimited), `max_output_tokens` (default `8192`; `context_length = max_input_tokens + max_output_tokens`), and optional `ca_file` (PEM CA bundle) |
| `[embeddings]` | `text-embedding-3-small` | Powers ChromaDB indexing & search. **`api_key` and `ca_file` automatically fall back to `[llm]` if empty.** |
| `[podman].timeout` | `120` | Container execution timeout (seconds) |
| `[podman].run_flags` | `[]` | Extra Podman flags (`--network=none`, `--memory=512m`, `--cpus=1` are added by default unless overridden) |
| `[podman.images]` | `python:3.12-slim` | Per-role container images (`default`, `code`, `research`, etc.) |
| `[budget].max_tokens` | `0` | Global input+output token cap (`0` = unlimited) |
| `[budget].max_money` | `0.0` | Global USD spend cap (`0.0` = unlimited) |
| `[pricing."<model>"]` | *(built-in fallback)* | `input` and `output` USD per 1M tokens when API omits `total_cost` |
| `[mcp]` | `127.0.0.1:8000` | Streamable HTTP MCP bind `host`, `port` (`0.0.0.0` for remote workers), and optional `api_key` (enforces `Authorization: Bearer` / `X-API-Key`; falls back to `EREBOR_MCP_API_KEY`) |
| `[dashboard]` | `127.0.0.1:8080` | FastAPI web dashboard bind host & port |
| `[paper].max_turns` | `30` | Default maximum tool-calling turns for agentic paper generation (overridable per run via `/paper` **Max loops** input or MCP `create_paper(max_turns=...)`) |

---

## 3. `orchestrator.toml` (Orchestrator)

Sample: [`configs/orchestrator.toml`](../configs/orchestrator.toml).

| Key | Default | Description |
| --- | --- | --- |
| `daemon_endpoint` | `"http://127.0.0.1:8000/mcp"` | Daemon MCP URL |
| `daemon_api_key` | `""` *(or `EREBOR_MCP_API_KEY`)* | Optional API key matching `[mcp].api_key` in `erebor.toml` |
| `poll_interval` | `1.0` | Seconds between queue-management ticks |
| `max_concurrent_judgements` | `4` | Max concurrent LLM vetting/verification calls |
| `max_followup_depth` | `5` | Max rewrite chain depth for a failed task |
| `max_requeues` | *(inherits daemon)* | Optional override for per-task retry cap |
| `escalate_on_requeue` | `true` | Bump difficulty `easy → medium → hard` on requeue/rewrite |
| `max_decomposition_tasks` | `60` | Total DAG task ceiling (`0` = unlimited) |
| `max_decomposition_per_call` | `15` | Max sub-tasks requested per decompose/expand call |
| `max_decomposition_depth` | `10` | Max DAG depth from root tasks |
| `allow_early_stop` | `true` | Allow early stopping once verified findings answer the question |
| `[difficulty]` | `easy=55, medium=30, hard=15` | Target difficulty mix across the full plan |
| `[llm]` | `gpt-4o-mini` | Model for decomposition, expansion, vetting, verification, rewriting, and reports (`timeout` also controls the per-judgement verifier deadline; supports `max_input_tokens`, `max_output_tokens`, `context_length = max_input_tokens + max_output_tokens`, `ca_file`; verified at startup via `ping`) |
| `[prompts]` | `dir = "prompts"` | Prompt override directory (`prompts/agents/`, `prompts/orchestrator/`, `prompts/paper/`, `prompts/kg/`) plus `base_system_prompt`, `base_system_prompt_file`, `append_system_prompt`, `append_system_prompt_file` |
| `[skills]` | `dir = "skills"` | Skill directory (`skills/<name>/SKILL.md` with required YAML `name` + `description` frontmatter), `global_skills = [...]`, `disabled_skills = [...]`. Paths resolve relative to `orchestrator.toml`'s directory (or use an absolute path). |
| `[tools.<name>]` | *(none)* | Custom tools (`type = "builtin" \| "http" \| "mcp"`), published automatically to the daemon for all workers. For `type = "mcp"`, supports Streamable HTTP (`url`, `headers`, `ca_file`) or stdio (`command`, `args`, `env`), `description`, `allowed_types`, `include_tools`, `exclude_tools`. |
| `[[agent_types]]` | *(7 built-in roles)* | Role personas (`id`, `name`, `description`, `system_prompt`, `system_prompt_file`, `replace_base_prompt`, `tools`, `skills`, `disabled_skills`) |

---

## 4. `agent.toml` (Workers)

Sample: [`configs/agent.toml`](../configs/agent.toml).

| Key | Default | Description |
| --- | --- | --- |
| `daemon_endpoint` | `"http://127.0.0.1:8000/mcp"` | Daemon MCP URL |
| `daemon_api_key` | `""` *(or `EREBOR_MCP_API_KEY`)* | Optional API key matching `[mcp].api_key` in `erebor.toml` |
| `max_loop_iterations` | `5` *(sample: `10`)* | Max outer completion-gate iterations per task |
| `max_tool_turns` | `0` *(auto `max(3, iters * 3)`)* | Hard cap on tool-calling turns per task |
| `stream_transcript` | `true` | Stream deltas to `/task/{id}` on non-tool turns |
| `workdir` | `""` *(cwd)* | Explicit worker identity/staging directory |
| `allowed_types` | `[]` *(all)* | Optional role allowlist (overridden by `--types`) |
| `allowed_difficulties` | `[]` *(all)* | Optional difficulty allowlist (overridden by `--difficulties`) |
| `[llm]` / `[llm.easy]` / `[llm.medium]` / `[llm.hard]` | `gpt-4o-mini` | Base LLM and per-difficulty overrides (`max_input_tokens` default `128000`, `max_output_tokens` default `8192`, `context_length = max_input_tokens + max_output_tokens`, optional `ca_file`) |

---

## Provider & Tuning Recipes

### OpenAI (Budget-Capped, Difficulty Ladder)

```toml
# agent.toml
[llm]
api_key = "sk-..."
base_url = "https://api.openai.com/v1"
model = "gpt-4o-mini"
timeout = 180
max_output_tokens = 16384

[llm.hard]
model = "gpt-4o"
max_output_tokens = 32768
```

### OpenRouter (Mixed Fast + Reasoning Models)

```toml
# agent.toml
[llm]
api_key = "sk-or-..."
base_url = "https://openrouter.ai/api/v1"
model = "qwen/qwen3-32b"
timeout = 360
max_output_tokens = 16384
reasoning_effort = "medium"

[llm.easy]
model = "qwen/qwen3-8b"
reasoning_effort = "low"

[llm.hard]
model = "deepseek/deepseek-r1"
max_output_tokens = 32768
reasoning_effort = "medium"
timeout = 540
```

### Local vLLM / Ollama

```toml
# agent.toml (for a local GPU worker pool pinned to easy/medium)
allowed_difficulties = ["easy", "medium"]

[llm]
api_key = "local"
base_url = "http://127.0.0.1:11434/v1"
model = "qwen2.5-coder:32b"
timeout = 300
max_output_tokens = 8192
```

### Large Initial Decomposition (`max_decomposition_per_call`)

When setting a large `max_decomposition_per_call` (e.g., `100`–`150`) in `orchestrator.toml`, ensure:
1. `max_decomposition_per_call` is above all `[section]` headers.
2. `max_decomposition_tasks` is `>= max_decomposition_per_call` (or `0` for unlimited).
3. `[llm].max_output_tokens` is generous (e.g. `16384`–`32768`) so the model doesn't truncate mid-plan.

---

## Operational Recipes

### 1. Shared `prompts/` & `skills/` Library Across Multiple Runs

The repo-root [`prompts/`](../prompts/) and [`skills/`](../skills/) directories serve as Erebor's **official shared starter library** — you can point runs directly at them (or fork/customize them as needed) while keeping per-run state isolated under `runs/<run_id>/`:

```text
erebor/                           # Official shared starter library
├── prompts/{agents,orchestrator,paper,kg}/*.md
└── skills/<skill-name>/SKILL.md  # 10 on-demand domain skills (5 core built-ins stay wired per role)

runs/08/                          # Per-run isolated workspace
├── configs/{erebor,orchestrator,agent,problem}.toml
├── queue/                        # erebor daemon cwd (erebor.db, artefacts/, vector_store/)
└── agents/
    ├── orchestrator/             # erebor orchestrator cwd
    └── workers/                  # erebor agent cwd
```

Point `runs/08/configs/orchestrator.toml` at your shared library using absolute paths (or paths relative to `orchestrator.toml`):

```toml
# runs/08/configs/orchestrator.toml
[prompts]
dir = "/path/to/erebor/prompts"

[skills]
dir = "/path/to/erebor/skills"
global_skills = []
disabled_skills = []
```

Because the orchestrator resolves and publishes prompts and skills to the daemon on startup, all local and remote workers automatically receive them without copying `prompts/` or `skills/` into each run folder. Keep the 5 built-in skills wired per role via `[[agent_types]] skills = [...]` and let the 10 domain skills in `skills/` load on demand via `load_skill`.

### 2. External MCP Servers (Primary Literature & Tooling Workflow)

For production research runs, configure external MCP servers under `[tools.<name>]` (`type = "mcp"`) in `orchestrator.toml` as your primary literature and domain-tooling workflow. The orchestrator publishes `[tools.*]` to the daemon via `set_tool_configs`; workers auto-discover every remote tool as `mcp__<name>__<tool>` and receive an `AVAILABLE EXTERNAL MCP TOOLS` guide in their system prompt.

#### arXiv MCP Server (Streamable HTTP — Primary Literature Workflow)
```toml
[tools.arxiv]
type = "mcp"
transport = "http"                         # auto-detected from url; follows HTTP 307/308 redirects
url = "http://127.0.0.1:8120/mcp"
description = "arXiv search, full-text/LaTeX section reader, and citation graph"
timeout = 30.0
# Optional filtering & role gating:
# include_tools = ["search_papers", "download_paper", "read_paper", "get_abstract", "citation_graph"]
# exclude_tools = ["watch_topic", "check_alerts"]
# allowed_types = ["research", "reviewer", "planner"]

[[agent_types]]
id = "research"
...
tools = ["web_search", "arxiv", "read", "write"]   # replaces built-in arxiv_search/fetch_arxiv
```

#### Semantic Scholar MCP Server (Streamable HTTP)
```toml
[tools.semantic_scholar]
type = "mcp"
transport = "http"
url = "http://127.0.0.1:8121/mcp"
headers = { "x-api-key" = "..." }          # optional API key header
description = "Semantic Scholar paper search, citation counts, and reference graphs"
timeout = 30.0
allowed_types = ["research", "reviewer", "extraction"]
```

#### GitHub MCP Server (stdio)
```toml
[tools.github]
type = "mcp"
transport = "stdio"
command = "npx"
args = ["-y", "@modelcontextprotocol/server-github"]
env = { GITHUB_PERSONAL_ACCESS_TOKEN = "ghp_..." }
description = "Search repositories, read reference implementations, and inspect issues/PRs"
allowed_types = ["research", "code", "reviewer"]
```

#### Read-Only Local Dataset / Filesystem MCP Server (stdio)
```toml
[tools.datasets]
type = "mcp"
transport = "stdio"
command = "npx"
args = ["-y", "@modelcontextprotocol/server-filesystem", "/data/benchmarks"]
description = "Inspect local benchmark datasets and ground-truth reference files"
allowed_types = ["code", "extraction"]
```

### 3. Private / Enterprise Endpoints & Custom CA Bundles (`ca_file`)

When calling private OpenAI-compatible gateways, corporate TLS-inspecting proxies, or HTTPS MCP servers signed by an internal CA, set `ca_file` to your PEM CA bundle:

```toml
# erebor.toml (daemon)
[llm]
api_key = "..."
base_url = "https://llm.internal.corp/v1"
model = "gpt-4o-mini"
ca_file = "/etc/pki/tls/certs/corp-ca-bundle.pem"  # automatically inherited by [embeddings]

# orchestrator.toml
[llm]
api_key = "..."
base_url = "https://llm.internal.corp/v1"
model = "gpt-4o"
ca_file = "/etc/pki/tls/certs/corp-ca-bundle.pem"

[tools.internal_docs]
type = "mcp"
url = "https://mcp.internal.corp/mcp"
headers = { Authorization = "Bearer ..." }
ca_file = "/etc/pki/tls/certs/corp-ca-bundle.pem"

# agent.toml
[llm]
api_key = "..."
base_url = "https://llm.internal.corp/v1"
model = "gpt-4o-mini"
ca_file = "/etc/pki/tls/certs/corp-ca-bundle.pem"  # inherited by [llm.easy|medium|hard]
```

Relative `ca_file` paths resolve relative to the `.toml` file's directory, and `~` is expanded. Erebor validates that the file exists at client construction time so misconfigured paths fail fast.

### 4. Recommended Model Tiers & Cost / Runtime Expectations

A typical **30–60 task** research run balances speed, cost, and reasoning depth by assigning different models to each role and difficulty tier:

| Process / Tier | Recommended Profile | Typical Role in the Run |
| --- | --- | --- |
| **Orchestrator (`orchestrator.toml`)** | Fast, strong instruction-following model (`temperature = 0.2`) | Decomposes the DAG, audits citations & container logs, judges `VERIFY` / `REQUEUE` / `FAIL`. |
| **Worker `[llm.easy]`** | Fast low-cost model (`reasoning_effort = "low"`, `max_output_tokens = 16384+`) | Literature gathering, extraction, baseline setup (~55–65% of tasks). |
| **Worker `[llm.medium]`** | Mid-tier coding/reasoning model (`reasoning_effort = "low"` or `"medium"`) | Algorithm implementations, benchmarks, and requeued `easy` tasks (~25–30% of tasks). |
| **Worker `[llm.hard]`** | Frontier reasoning model (`max_output_tokens = 32768+`, `timeout = 360+`) | Novel proofs, counterexample analysis, and hard theoretical synthesis (~5–15% of tasks). |
| **Daemon `[llm]` (KG & Paper Author)** | Strong long-context tool-calling model | Extracts Knowledge Graph triples on verification and drives `/paper` multi-turn paper authoring. |

**Ballpark cost & runtime (30–60 tasks, 4–8 parallel workers):**
- **Runtime:** ~20–60 minutes depending on container benchmark duration and provider latency.
- **Spend:** ~$0.15–$2.00 with flash/open-weight models (e.g. OpenRouter Qwen/DeepSeek/GLM tiers), or ~$3–$15 with frontier proprietary models on `hard` + paper authoring. Use `[budget] max_money` in `erebor.toml` to enforce a hard spend ceiling.
