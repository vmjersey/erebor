# Multi-Machine & Remote Worker Deployment

Erebor is architected for **zero shared disk** between the daemon, orchestrator, and worker pools. Every process communicates strictly over **Streamable HTTP MCP**, so you can scale from a single laptop to a heterogeneous cluster of remote CPU and GPU machines.

---

## Network Topology

```mermaid
flowchart LR
    subgraph HostA["Daemon Host (10.0.0.10)"]
        D["erebor daemon<br/>MCP :8000 · Dashboard :8080<br/>SQLite · ChromaDB · artefacts/"]
        O["erebor orchestrator"]
        O <-->|localhost:8000/mcp| D
    end

    subgraph HostB["GPU / Podman Box (10.0.0.20)"]
        W1["erebor agent -n 4<br/>--name gpu-box<br/>--types code,planner<br/>--difficulties medium,hard"]
    end

    subgraph HostC["Lightweight Laptop (10.0.0.30)"]
        W2["erebor agent -n 4<br/>--name laptop<br/>--types research,reviewer<br/>--difficulties easy"]
    end

    W1 <-->|http://10.0.0.10:8000/mcp| D
    W2 <-->|http://10.0.0.10:8000/mcp| D
```

---

## Step-by-Step Multi-Machine Setup

### 1. Configure the Daemon Host (`erebor.toml`)

Bind the MCP server (and optionally the dashboard) to `0.0.0.0`, and set an API key under `[mcp]` (generate one with `openssl rand -base64 32 | tr -d '=+/' | head -c 43; echo`):

```toml
[mcp]
host = "0.0.0.0"
port = 8000
api_key = "your-generated-key"   # optional; enforces Bearer / X-API-Key on /mcp (or set EREBOR_MCP_API_KEY)

[dashboard]
host = "0.0.0.0"
port = 8080
```

Launch the daemon from the run's `queue/` directory:
```bash
cd my_run/queue
erebor daemon --config ../configs/erebor.toml --problem ../configs/problem.toml
```

> **Security Note:** Enable `[mcp].api_key` (or `EREBOR_MCP_API_KEY`) whenever binding `/mcp` to `0.0.0.0`. The web dashboard on `:8080` does not have built-in authentication — always bind `0.0.0.0` only on a private LAN, WireGuard VPN, or Tailscale tailnet and never expose `:8080` directly to the public internet.

### 2. Launch the Orchestrator

The orchestrator can run on the daemon host or on any machine that can reach `http://<daemon-host>:8000/mcp`:

```toml
# orchestrator.toml
daemon_endpoint = "http://10.0.0.10:8000/mcp"
daemon_api_key = "your-generated-key"   # must match [mcp].api_key (or set EREBOR_MCP_API_KEY)
```

```bash
cd my_run/agents/orchestrator
erebor orchestrator --config ../../configs/orchestrator.toml
```

### 3. Prepare & Launch Remote Worker Pools

On each remote worker host:
1. Install Erebor (`pip install -e .`).
2. If this host will run `code` or `planner` tasks, install **Podman** and build `Containerfile.sandbox` if `[podman.images]` uses `erebor-sandbox:latest`:
   ```bash
   podman build -t erebor-sandbox:latest -f Containerfile.sandbox .
   ```
3. Point `agent.toml` at the daemon:
   ```toml
   daemon_endpoint = "http://10.0.0.10:8000/mcp"
   daemon_api_key = "your-generated-key"   # must match [mcp].api_key (or set EREBOR_MCP_API_KEY)
   ```
4. Launch workers with a distinct `--name` per host and optional `--types` / `--difficulties` specialization:
   ```bash
   # On GPU / Podman machine
   erebor agent -n 4 --config agent.toml --name gpu-box --types code,planner --difficulties medium,hard

   # On lightweight machine (no Podman required)
   erebor agent -n 4 --config agent.toml --name laptop --types research,reviewer --difficulties easy
   ```

---

## How Zero-Shared-Disk Sync Works

1. **Config, Prompt, Skill & Tool Sync:** On `register_agent` (and refreshed on `claim_task`), remote workers inherit `[podman]`, `[pricing.*]`, `[[agent_types]]`, and `[tools.*]` from the daemon. Custom prompts, wired skills, and on-demand `skills/<name>/SKILL.md` catalogs are embedded inline by the orchestrator so remote workers never need access to the orchestrator's filesystem.
   - **External MCP servers across machines:** For `[tools.<name>]` with `type = "mcp"`, use a **host-reachable IP or DNS name** (e.g. `http://100.x.y.z:8120/mcp`, not `127.0.0.1`) for `transport = "http"` servers so remote workers can connect directly. For `transport = "stdio"` servers, ensure the configured `command` binary (e.g. `npx`, `python`, or custom MCP binary) is installed on every worker host that runs those roles.
2. **Per-Task Artefact Staging:** On `claim_task`, the worker downloads prior task artefacts and parent dependency artefacts over MCP (`get_artefact`) into `<workdir>/staged/task-<id>/` and `<workdir>/staged/task-<id>/_parents/task-<pid>/`, mounting them into Podman at `/work` and `/work/parents/task-<pid>:ro`.
3. **Recursive Upload:** Before `submit_result`, the worker recursively walks its staging directory (including subdirectories such as `plots/` or `data/`) and uploads all new/modified text and binary files back to the daemon via `save_artefact`.
4. **Hostname-Scoped PID Slot Discovery:** When scaling up with `erebor agent -n N` on a host, Erebor filters live PID checks from `erebor://agents` by `socket.gethostname()`, preventing PID collisions across different machines.

---

## Safe Restarts & Crash Recovery

- **Restarting `erebor daemon` mid-run:** All state (`erebor.db`, `vector_store/`, `artefacts/`, token/USD counters) persists on disk. On startup, the daemon reclaims only **expired** `running` leases (`reset_expired_running()`), leaving live workers undisturbed.
- **Restarting `erebor orchestrator` mid-run:** By default, orchestrator startup also reclaims only expired leases so active workers can finish and submit their work cleanly. If you want to forcefully return all currently `running` tasks to `queued`, pass:
  ```bash
  erebor orchestrator --config orchestrator.toml --reset-running
  ```
- **Worker crashes or `Ctrl-C`:** Workers renew their lease every `lease_ttl_seconds / 4`. On `SIGINT`/`SIGTERM`, workers save partial work to `partial_result.md`, call `release_task`, and exit cleanly; on a hard crash, another worker adopts the task once `lease_ttl_seconds` lapses.
