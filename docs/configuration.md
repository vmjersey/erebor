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
| `[[agent_types]]`, `[prompts]`, `[skills]` | `orchestrator.toml` | Daemon → Workers | No (orchestrator is single source of truth) |
| `[llm.easy]` / `medium` / `hard` | `agent.toml` | Worker-local only | Per worker pool |
| `[tools.<name>]` | `agent.toml` | Worker-local only | Per worker pool |

### Path Resolution & Environment Variables

- **Runtime paths** (`sqlite_path`, `artefacts_path`, `[vector_db].path`, `[logging].file`, `[logging].audit_path`) resolve **relative to each process's current working directory (`cwd`)**, not the directory containing the `.toml` file.
- **Env overrides:**
  - `EREBOR_CONFIG` — default `--config` for `erebor daemon` and CLI control commands (`status`, `budget`, `agents`, `publish`, `paper`, `end`).
  - `EREBOR_ORCHESTRATOR_CONFIG` — default `--config` for `erebor orchestrator` (falls back to `./orchestrator.toml`, then `EREBOR_CONFIG`).
  - `EREBOR_AGENT_CONFIG` — default `--config` for `erebor agent`.

---

## 1. `problem.toml`

Passed to `erebor daemon --problem path/to/problem.toml` to arm a new run (ignored if the run is already `running`):

```toml
question = "Design a sub-quadratic streaming algorithm for approximate graph triangle counting under edge deletions, and benchmark its variance against reservoir sampling."
```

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
| `[llm]` | `gpt-4o-mini` | Powers KG extraction on `verify_task` and agentic paper generation (`/paper`); supports optional `ca_file` (PEM CA bundle) |
| `[embeddings]` | `text-embedding-3-small` | Powers ChromaDB indexing & search. **`api_key` and `ca_file` automatically fall back to `[llm]` if empty.** |
| `[podman].timeout` | `120` | Container execution timeout (seconds) |
| `[podman].run_flags` | `[]` | Extra Podman flags (`--network=none`, `--memory=512m`, `--cpus=1` are added by default unless overridden) |
| `[podman.images]` | `python:3.12-slim` | Per-role container images (`default`, `code`, `research`, etc.) |
| `[budget].max_tokens` | `0` | Global input+output token cap (`0` = unlimited) |
| `[budget].max_money` | `0.0` | Global USD spend cap (`0.0` = unlimited) |
| `[pricing."<model>"]` | *(built-in fallback)* | `input` and `output` USD per 1M tokens when API omits `total_cost` |
| `[mcp]` | `127.0.0.1:8000` | Streamable HTTP MCP bind host & port (`0.0.0.0` for remote workers) |
| `[dashboard]` | `127.0.0.1:8080` | FastAPI web dashboard bind host & port |

---

## 3. `orchestrator.toml` (Orchestrator)

Sample: [`configs/orchestrator.toml`](../configs/orchestrator.toml).

| Key | Default | Description |
| --- | --- | --- |
| `daemon_endpoint` | `"http://127.0.0.1:8000/mcp"` | Daemon MCP URL |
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
| `[llm]` | `gpt-4o-mini` | Model for decomposition, expansion, vetting, verification, rewriting, and reports (verified at startup via `ping`; exits with error if missing or unreachable) |
| `[prompts]` | `dir = "prompts"` | Prompt override directory (`prompts/agents/`, `prompts/orchestrator/`, `prompts/paper/`, `prompts/kg/`) plus `base_system_prompt`, `base_system_prompt_file`, `append_system_prompt`, `append_system_prompt_file` |
| `[skills]` | `dir = "skills"` | Skill directory (`skills/<name>/SKILL.md` with required YAML `name` + `description` frontmatter), `global_skills = [...]`, `disabled_skills = [...]`. Paths resolve relative to `orchestrator.toml`'s directory (or use an absolute path). |
| `[[agent_types]]` | *(7 built-in roles)* | Role personas (`id`, `name`, `description`, `system_prompt`, `system_prompt_file`, `replace_base_prompt`, `tools`, `skills`, `disabled_skills`) |

---

## 4. `agent.toml` (Workers)

Sample: [`configs/agent.toml`](../configs/agent.toml).

| Key | Default | Description |
| --- | --- | --- |
| `daemon_endpoint` | `"http://127.0.0.1:8000/mcp"` | Daemon MCP URL |
| `max_loop_iterations` | `5` *(sample: `10`)* | Max outer completion-gate iterations per task |
| `max_tool_turns` | `0` *(auto `max(3, iters * 3)`)* | Hard cap on tool-calling turns per task |
| `stream_transcript` | `true` | Stream deltas to `/task/{id}` on non-tool turns |
| `workdir` | `""` *(cwd)* | Explicit worker identity/staging directory |
| `allowed_types` | `[]` *(all)* | Optional role allowlist (overridden by `--types`) |
| `allowed_difficulties` | `[]` *(all)* | Optional difficulty allowlist (overridden by `--difficulties`) |
| `[llm]` / `[llm.easy]` / `[llm.medium]` / `[llm.hard]` | `gpt-4o-mini` | Base LLM and per-difficulty overrides |
| `[tools.<name>]` | *(none)* | Custom tools (`type = "builtin" \| "http" \| "mcp"`). For `type = "mcp"`, supports Streamable HTTP (`url`, `headers`, `ca_file`) or stdio (`command`, `args`, `env`), `description`, `allowed_types`, `include_tools`, `exclude_tools`; tools auto-discover on startup as `mcp__<name>__<tool>` with a system-prompt usage guide. |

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
