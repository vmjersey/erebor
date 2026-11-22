"""Configuration models and TOML loaders for erebor.toml (daemon) and agent.toml."""
from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any


class TaskState(StrEnum):
    PROPOSED = "proposed"
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    VERIFIED = "verified"
    INCOMPLETE = "incomplete"
    FAILED = "failed"
    REMOVED = "removed"


class RunStatus(StrEnum):
    IDLE = "idle"
    RUNNING = "running"
    ANSWERED = "answered"
    ENDED = "ended"
    BUDGET_EXHAUSTED = "budget_exhausted"


EREBOR_STATES = {s.value for s in TaskState}
RESUME_CONTEXT_CHARS = 4_000


@dataclass
class LLMConfig:
    api_key: str = ""
    base_url: str = "https://api.openai.com/v1"
    model: str = "gpt-4o-mini"
    timeout: float = 60.0  # per-request timeout (seconds); end of hang on unresponsive endpoints
    max_retries: int = 1
    max_output_tokens: int = 8192  # max output tokens per completion; a generous cap so providers don't truncate mid-sentence


@dataclass
class EmbeddingsConfig:
    api_key: str = ""
    base_url: str = "https://api.openai.com/v1"
    model_name: str = "text-embedding-3-small"


@dataclass
class PodmanConfig:
    images: dict[str, str] = field(default_factory=dict)  # agent_type -> image
    run_flags: list[str] = field(default_factory=list)


@dataclass
class BudgetConfig:
    max_tokens: int = 0  # 0 = unlimited
    max_money: float = 0.0  # 0 = unlimited


@dataclass
class LoggingConfig:
    file: str | None = None
    level: str = "INFO"
    audit_path: str = "audit.jsonl"


@dataclass
class ServerEndpoint:
    host: str = "127.0.0.1"
    port: int = 8000


@dataclass
class EreborConfig:
    llm: LLMConfig = field(default_factory=LLMConfig)
    embeddings: EmbeddingsConfig = field(default_factory=EmbeddingsConfig)
    vector_db_path: str = "vector_store"
    sqlite_path: str = "erebor.db"
    artefacts_path: str = "artefacts"
    podman: PodmanConfig = field(default_factory=PodmanConfig)
    budget: BudgetConfig = field(default_factory=BudgetConfig)
    pricing: dict[str, tuple[float, float]] = field(default_factory=dict)  # model -> (in,out) per 1M tokens
    orchestrator_agent_max: int = 3
    lease_ttl_seconds: float = 240.0
    orchestrator_stale_seconds: float = 60.0  # how old a heartbeat may be before the dashboard flags the orchestrator as stuck
    max_followup_depth: int = 5
    max_requeues: int = 3  # 0 = unlimited: requeues granted per task before it's given up on
    max_decomposition_tasks: int = 60  # ceiling for the number of sub-tasks to grow toward; 0 = unlimited
    max_decomposition_per_call: int = 15  # how many sub-tasks a single decompose/expand call returns
    max_decomposition_depth: int = 10  # max depth of the sub-task dependency tree
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    dashboard: ServerEndpoint = field(default_factory=ServerEndpoint)
    mcp: ServerEndpoint = field(default_factory=ServerEndpoint)


@dataclass
class ToolParam:
    """A request parameter for a config-defined HTTP tool."""

    name: str
    kind: str = "query"  # query | path | header
    required: bool = False
    default: Any = None


@dataclass
class ToolConfig:
    """A tool defined in agent.toml under [tools.<name>].

    type="builtin" resolves `name` against the built-in registry (arxiv_search,
    web_search, execute, ...). type="http" defines a config-driven request the
    harness executes directly (e.g. a repository search API).
    """

    name: str
    description: str = ""
    type: str = "builtin"  # builtin | http
    method: str = "GET"
    url: str = ""
    params: list[ToolParam] = field(default_factory=list)
    headers: dict[str, str] = field(default_factory=dict)


@dataclass
class AgentType:
    id: str
    name: str
    description: str
    system_prompt: str
    tools: list[str] = field(default_factory=list)
    skills: list[str] = field(default_factory=list)


@dataclass
class AgentConfig:
    llm: LLMConfig = field(default_factory=LLMConfig)
    podman: PodmanConfig = field(default_factory=PodmanConfig)
    agent_types: list[AgentType] = field(default_factory=list)
    max_loop_iterations: int = 5
    stream_transcript: bool = True
    tools: dict[str, ToolConfig] = field(default_factory=dict)  # name -> tool definition
    daemon_endpoint: str = "http://127.0.0.1:8000/mcp"
    workdir: str = ""  # optional explicit run directory (defaults to the process cwd)
    config_dir: str = ""  # directory containing agent.toml (for resolving relative skill files)
    pricing: dict[str, tuple[float, float]] = field(default_factory=dict)  # model -> (in,out) per 1M tokens


@dataclass
class Problem:
    question: str = ""


def _server(raw: dict[str, Any] | None, default: ServerEndpoint) -> ServerEndpoint:
    if not raw:
        return default
    return ServerEndpoint(host=raw.get("host", default.host), port=raw.get("port", default.port))


def _base(path: str | Path) -> Path:
    return Path(path).resolve().parent


def load_erebor_config(path: str | Path) -> EreborConfig:
    base = _base(path)
    data = tomllib.loads(Path(path).read_text())
    cfg = EreborConfig()

    def rel(p: str) -> str:
        pth = Path(p)
        return str(pth if pth.is_absolute() else (base / pth))

    cfg.vector_db_path = rel(data.get("vector_db", {}).get("path", cfg.vector_db_path))
    cfg.sqlite_path = rel(data.get("sqlite_path", cfg.sqlite_path))
    cfg.artefacts_path = rel(data.get("artefacts_path", cfg.artefacts_path))

    if "llm" in data:
        l = parse_llm(data["llm"])
        cfg.llm = l
    if "embeddings" in data:
        e = data["embeddings"]
        cfg.embeddings = EmbeddingsConfig(
            api_key=e.get("api_key", cfg.embeddings.api_key),
            base_url=e.get("base_url", cfg.embeddings.base_url),
            model_name=e.get("model_name", cfg.embeddings.model_name),
        )

    if "podman" in data:
        cfg.podman = parse_podman(data["podman"])

    if "budget" in data:
        b = data["budget"]
        cfg.budget = BudgetConfig(max_tokens=int(b.get("max_tokens", 0)), max_money=float(b.get("max_money", 0.0)))

    if "pricing" in data:
        cfg.pricing = parse_pricing(data["pricing"])

    cfg.orchestrator_agent_max = int(data.get("orchestrator_agent_max", cfg.orchestrator_agent_max))
    cfg.lease_ttl_seconds = float(data.get("lease_ttl_seconds", cfg.lease_ttl_seconds))
    cfg.orchestrator_stale_seconds = float(data.get("orchestrator_stale_seconds", cfg.orchestrator_stale_seconds))
    cfg.max_followup_depth = int(data.get("max_followup_depth", cfg.max_followup_depth))
    cfg.max_requeues = int(data.get("max_requeues", cfg.max_requeues))
    cfg.max_decomposition_tasks = int(data.get("max_decomposition_tasks", cfg.max_decomposition_tasks))
    cfg.max_decomposition_per_call = int(data.get("max_decomposition_per_call", cfg.max_decomposition_per_call))
    cfg.max_decomposition_depth = int(data.get("max_decomposition_depth", cfg.max_decomposition_depth))

    if "logging" in data:
        lg = data["logging"]
        cfg.logging = LoggingConfig(
            file=rel(lg.get("file")) if lg.get("file") else None,
            level=lg.get("level", "INFO"),
            audit_path=rel(lg.get("audit_path", "audit.jsonl")),
        )

    if "dashboard" in data:
        cfg.dashboard = _server(data["dashboard"], cfg.dashboard)
    if "mcp" in data:
        cfg.mcp = _server(data["mcp"], cfg.mcp)

    return cfg


def parse_llm(raw: dict[str, Any]) -> LLMConfig:
    defaults = LLMConfig()
    return LLMConfig(
        api_key=raw.get("api_key", defaults.api_key),
        base_url=raw.get("base_url", defaults.base_url),
        model=raw.get("model", defaults.model),
        timeout=float(raw.get("timeout", defaults.timeout)),
        max_retries=int(raw.get("max_retries", defaults.max_retries)),
        max_output_tokens=int(raw.get("max_output_tokens", defaults.max_output_tokens)),
    )


def parse_podman(raw: dict[str, Any]) -> PodmanConfig:
    if not isinstance(raw, dict):
        return PodmanConfig()
    return PodmanConfig(images=dict(raw.get("images", {})), run_flags=list(raw.get("run_flags", [])))


def parse_pricing(raw: dict[str, Any]) -> dict[str, tuple[float, float]]:
    out: dict[str, tuple[float, float]] = {}
    if not isinstance(raw, dict):
        return out
    for model, costs in raw.items():
        if isinstance(costs, dict):
            out[str(model)] = (float(costs.get("input", 0.0)), float(costs.get("output", 0.0)))
    return out


def load_problem(path: str | Path) -> Problem:
    data = tomllib.loads(Path(path).read_text())
    return Problem(question=data.get("question", ""))


def load_agent_config(path: str | Path) -> AgentConfig:
    data = tomllib.loads(Path(path).read_text())
    cfg = AgentConfig()
    cfg.config_dir = str(_base(path))

    if "llm" in data:
        cfg.llm = parse_llm(data["llm"])

    if "podman" in data:
        cfg.podman = parse_podman(data["podman"])

    for raw in data.get("agent_types", []):
        cfg.agent_types.append(
            AgentType(
                id=raw["id"],
                name=raw.get("name", raw["id"]),
                description=raw.get("description", ""),
                system_prompt=raw.get("system_prompt", ""),
                tools=list(raw.get("tools", [])),
                skills=list(raw.get("skills", [])),
            )
        )

    cfg.max_loop_iterations = int(data.get("max_loop_iterations", cfg.max_loop_iterations))
    cfg.stream_transcript = bool(data.get("stream_transcript", cfg.stream_transcript))
    cfg.tools = parse_tools(data.get("tools", {}) or {})
    cfg.daemon_endpoint = data.get("daemon_endpoint", cfg.daemon_endpoint)
    cfg.workdir = data.get("workdir", cfg.workdir)

    if "pricing" in data:
        cfg.pricing = parse_pricing(data["pricing"])

    return cfg


def parse_tools(raw: dict[str, Any]) -> dict[str, ToolConfig]:
    """Parse the `[tools.<name>]` section of agent.toml into ToolConfig objects."""
    out: dict[str, ToolConfig] = {}
    for name, block in raw.items():
        if not isinstance(block, dict):
            continue
        tc = ToolConfig(name=str(name))
        tc.type = str(block.get("type", "builtin"))
        tc.description = str(block.get("description", ""))
        tc.method = str(block.get("method", "GET")).upper()
        tc.url = str(block.get("url", ""))
        tc.headers = {str(k): str(v) for k, v in (block.get("headers") or {}).items()}
        for p in block.get("params") or []:
            if isinstance(p, str):
                tc.params.append(ToolParam(name=p, kind="query"))
            elif isinstance(p, dict):
                tc.params.append(
                    ToolParam(
                        name=str(p.get("name", "")),
                        kind=str(p.get("in", p.get("kind", "query"))),
                        required=bool(p.get("required", False)),
                        default=p.get("default"),
                    )
                )
        out[name] = tc
    return out