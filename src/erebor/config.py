"""Configuration models and TOML loaders for erebor.toml (daemon) and agent.toml."""
from __future__ import annotations

import os
import tomllib
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any


class TaskState(StrEnum):
    PROPOSED = "proposed"
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    VERIFIED = "verified"
    FAILED = "failed"
    REMOVED = "removed"


class RunStatus(StrEnum):
    IDLE = "idle"
    RUNNING = "running"
    ANSWERED = "answered"
    ENDED = "ended"
    BUDGET_EXHAUSTED = "budget_exhausted"


EREBOR_STATES = {s.value for s in TaskState}
TASK_DIFFICULTIES = ("easy", "medium", "hard")
DEFAULT_DIFFICULTY = "medium"
RESUME_CONTEXT_CHARS = 4_000


def normalize_difficulty(value: str | None, default: str = DEFAULT_DIFFICULTY) -> str:
    """Normalize a task difficulty label to one of easy|medium|hard."""
    tok = (value or "").strip().lower()
    return tok if tok in TASK_DIFFICULTIES else default


def escalate_difficulty(value: str | None) -> str:
    """Bump a task difficulty up one tier (easy -> medium -> hard)."""
    cur = normalize_difficulty(value)
    idx = TASK_DIFFICULTIES.index(cur)
    return TASK_DIFFICULTIES[min(idx + 1, len(TASK_DIFFICULTIES) - 1)]


def max_difficulty(a: str | None, b: str | None) -> str:
    """Return the higher of two difficulty labels."""
    ia = TASK_DIFFICULTIES.index(normalize_difficulty(a))
    ib = TASK_DIFFICULTIES.index(normalize_difficulty(b))
    return TASK_DIFFICULTIES[max(ia, ib)]


@dataclass
class LLMConfig:
    api_key: str = ""
    base_url: str = "https://api.openai.com/v1"
    model: str = "gpt-4o-mini"
    timeout: float = 60.0  # per-request timeout (seconds); end of hang on unresponsive endpoints
    max_retries: int = 1
    max_input_tokens: int = 128000  # max input/prompt tokens per request (0 = unlimited)
    max_output_tokens: int = 8192  # max output tokens per completion; a generous cap so providers don't truncate mid-sentence
    temperature: float = 0.2
    reasoning_effort: str = ""  # optional: "low" | "medium" | "high" (for reasoning models)
    ca_file: str = ""  # optional path to custom PEM CA certificate bundle

    @property
    def context_length(self) -> int:
        """Total context window length (`max_input_tokens + max_output_tokens`)."""
        return int(self.max_input_tokens) + int(self.max_output_tokens)


@dataclass
class EmbeddingsConfig:
    api_key: str = ""
    base_url: str = "https://api.openai.com/v1"
    model_name: str = "text-embedding-3-small"
    timeout: float = 60.0
    ca_file: str = ""  # optional path to custom PEM CA certificate bundle (falls back to [llm].ca_file)


@dataclass
class PodmanConfig:
    images: dict[str, str] = field(default_factory=dict)  # agent_type -> image
    run_flags: list[str] = field(default_factory=list)
    timeout: int = 120  # default container execution timeout in seconds
    timeouts: dict[str, int] = field(default_factory=dict)  # easy|medium|hard -> timeout seconds

    def timeout_for_difficulty(self, difficulty: str | None) -> int:
        """Return container timeout (seconds) for a task's difficulty, falling back to `timeout`."""
        override = self.timeouts.get(normalize_difficulty(difficulty), 0)
        if override and int(override) > 0:
            return int(override)
        return max(1, int(self.timeout or 120))


@dataclass
class PaperConfig:
    max_turns: int = 30  # max LLM tool-calling turns for agentic research paper generation
    kg_hops: int = 2  # hops for KG cross-task bridges and default relational graph queries (1..5)
    thread_num: int = 4  # max worker threads for Stage 0 parallel corpus review (1..32)
    temperature: float | None = None  # optional temperature override for paper LLM requests (None = stage/LLM default)
    outline_passes: int = 2  # iterative Stage 0.75 outline architect + critic refinement passes (1..5)
    max_output_tokens: int = 16384  # max output tokens for paper stage LLM calls (Stage 0/0.5/0.75 & Reviewer #2)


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
    api_key: str = ""  # optional API key required on incoming MCP requests when set


@dataclass
class EreborConfig:
    llm: LLMConfig = field(default_factory=LLMConfig)
    kg_llm: LLMConfig | None = None  # optional [llm.kg] override for daemon KG extraction (inherits from [llm])
    embeddings: EmbeddingsConfig = field(default_factory=EmbeddingsConfig)
    vector_db_path: str = "vector_store"
    vector_chunk_chars: int = 3000
    vector_chunk_overlap: int = 300
    vector_max_distance: float = 0.55
    sqlite_path: str = "erebor.db"
    artefacts_path: str = "artefacts"
    podman: PodmanConfig = field(default_factory=PodmanConfig)
    paper: PaperConfig = field(default_factory=PaperConfig)
    budget: BudgetConfig = field(default_factory=BudgetConfig)
    pricing: dict[str, tuple[float, float]] = field(default_factory=dict)  # model -> (in,out) per 1M tokens
    lease_ttl_seconds: float = 240.0
    orchestrator_stale_seconds: float = 60.0  # how old a heartbeat may be before the dashboard flags the orchestrator as stuck
    max_followup_depth: int = 5
    max_requeues: int = 3  # 0 = unlimited: requeues granted per task before it's given up on
    escalate_on_requeue: bool = True  # bump easy -> medium -> hard on requeue/rewrite
    max_decomposition_tasks: int = 60  # ceiling for the number of sub-tasks to grow toward; 0 = unlimited
    max_decomposition_per_call: int = 15  # how many sub-tasks the initial decompose call returns
    max_expansion_per_call: int = 4  # how many sub-tasks each verified-task expansion call returns (0 = use max_decomposition_per_call)
    max_queued_tasks: int = 10  # pause automatic expansion while queued tasks >= this backlog cap (0 = unlimited)
    max_decomposition_depth: int = 10  # max depth of the sub-task dependency tree
    allow_early_stop: bool = False  # allow orchestrator to halt DAG expansion early once thoroughly answered
    difficulty_target: dict[str, int] = field(default_factory=lambda: {"easy": 55, "medium": 30, "hard": 15})
    agent_type_target: dict[str, int] = field(
        default_factory=lambda: {
            "research": 30,
            "planner": 25,
            "code": 20,
            "extraction": 10,
            "reviewer": 10,
            "editor": 5,
        }
    )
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

    - type="builtin": resolves `name` against the built-in registry (arxiv_search, web_search, execute, ...).
    - type="http": defines a config-driven HTTP request the harness executes directly.
    - type="mcp": connects to an external MCP server (Streamable HTTP via `url` or stdio via `command`+`args`),
      auto-discovers its tools on startup, and exposes them as `mcp__<name>__<tool>`.
    """

    name: str
    description: str = ""
    type: str = "builtin"  # builtin | http | mcp
    method: str = "GET"
    url: str = ""
    params: list[ToolParam] = field(default_factory=list)
    headers: dict[str, str] = field(default_factory=dict)
    # Optional fields for type = "mcp"
    transport: str = ""  # http | stdio (auto-detected from url / command if empty)
    ca_file: str = ""
    command: str = ""
    args: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    cwd: str = ""
    timeout: float = 30.0
    allowed_types: list[str] = field(default_factory=list)
    include_tools: list[str] = field(default_factory=list)
    exclude_tools: list[str] = field(default_factory=list)


@dataclass
class AgentPromptsConfig:
    """User customization for worker agent system prompts (`[prompts]` in orchestrator.toml / agent.toml)."""

    dir: str = "prompts"  # optional directory containing base.md, append.md, and <agent_type_id>.md
    base_system_prompt: str = ""  # inline replacement for built-in AGENT_SYSTEM
    base_system_prompt_file: str = ""  # path to .md/.txt file replacing AGENT_SYSTEM
    append_system_prompt: str = ""  # inline instructions appended to every agent's system prompt
    append_system_prompt_file: str = ""  # path to .md/.txt file appended to every agent's system prompt


@dataclass
class AgentSkillsConfig:
    """User customization for worker agent skills (`[skills]` in orchestrator.toml / agent.toml)."""

    dir: str = "skills"  # optional directory of custom/override *.md skill files
    global_skills: list[str] = field(default_factory=list)  # skills attached to all agent types
    disabled_skills: list[str] = field(default_factory=list)  # skill names to suppress globally


@dataclass
class AgentType:
    id: str
    name: str
    description: str
    system_prompt: str
    tools: list[str] = field(default_factory=list)
    skills: list[Any] = field(default_factory=list)
    system_prompt_file: str = ""
    replace_base_prompt: bool = False
    disabled_skills: list[str] = field(default_factory=list)
    base_system_prompt: str = ""
    append_system_prompt: str = ""
    available_skills: list[dict[str, str]] = field(default_factory=list)


@dataclass
class AgentConfig:
    llm: LLMConfig = field(default_factory=LLMConfig)
    llm_by_difficulty: dict[str, LLMConfig] = field(default_factory=dict)  # easy|medium|hard -> LLMConfig
    podman: PodmanConfig = field(default_factory=PodmanConfig)
    agent_types: list[AgentType] = field(default_factory=list)
    max_loop_iterations: int = 5
    max_tool_turns: int = 0  # 0 = auto max(3, max_loop_iterations * 3)
    max_tool_turns_by_difficulty: dict[str, int] = field(default_factory=dict)  # easy|medium|hard -> max_tool_turns
    stream_transcript: bool = True
    tools: dict[str, ToolConfig] = field(default_factory=dict)  # name -> tool definition (builtin | http | mcp)
    daemon_endpoint: str = "http://127.0.0.1:8000/mcp"
    daemon_api_key: str = ""  # optional API key for authenticating against the Erebor daemon MCP server
    workdir: str = ""  # optional explicit run directory (defaults to the process cwd)
    config_dir: str = ""  # directory containing agent.toml
    pricing: dict[str, tuple[float, float]] = field(default_factory=dict)  # model -> (in,out) per 1M tokens
    allowed_types: list[str] = field(default_factory=list)  # optional role filter (empty = all types)
    allowed_difficulties: list[str] = field(default_factory=list)  # optional difficulty filter (empty = all)

    def llm_for_difficulty(self, difficulty: str | None) -> LLMConfig:
        """Return the LLMConfig for a task's difficulty, falling back to the base `[llm]`."""
        return self.llm_by_difficulty.get(normalize_difficulty(difficulty), self.llm)

    def max_tool_turns_for_difficulty(self, difficulty: str | None) -> int:
        """Return the max tool turns cap for a task's difficulty, falling back to base `max_tool_turns` / auto."""
        override = self.max_tool_turns_by_difficulty.get(normalize_difficulty(difficulty), 0)
        if override and int(override) > 0:
            return int(override)
        return int(self.max_tool_turns or 0) or max(3, self.max_loop_iterations * 3)


@dataclass
class OrchestratorConfig:
    """Standalone configuration for `erebor orchestrator` (orchestrator.toml).

    Also compatible with `erebor.toml` via `load_orchestrator_config()`.
    """

    daemon_endpoint: str = "http://127.0.0.1:8000/mcp"
    daemon_api_key: str = ""  # optional API key for authenticating against the Erebor daemon MCP server
    poll_interval: float = 1.0
    max_concurrent_judgements: int = 4
    llm: LLMConfig = field(default_factory=LLMConfig)
    llm_by_difficulty: dict[str, LLMConfig] = field(default_factory=dict)  # [llm.easy|medium|hard] synced to worker agents
    verifier_llm: LLMConfig | None = None  # optional [verifier.llm] override (inherits unset fields from [llm])
    planner_llm: LLMConfig | None = None  # optional [planner.llm] override (inherits unset fields from [llm])
    pricing: dict[str, tuple[float, float]] = field(default_factory=dict)
    max_followup_depth: int = 5
    max_requeues: int | None = None  # None = inherit from daemon (erebor.toml)
    escalate_on_requeue: bool = True
    max_decomposition_tasks: int = 60
    max_decomposition_per_call: int = 15
    max_expansion_per_call: int = 4
    max_queued_tasks: int = 10
    max_decomposition_depth: int = 10
    allow_early_stop: bool = False
    difficulty_target: dict[str, int] = field(default_factory=lambda: {"easy": 55, "medium": 30, "hard": 15})
    agent_type_target: dict[str, int] = field(
        default_factory=lambda: {
            "research": 30,
            "planner": 25,
            "code": 20,
            "extraction": 10,
            "reviewer": 10,
            "editor": 5,
        }
    )
    agent_types: list[AgentType] = field(default_factory=list)
    tools: dict[str, ToolConfig] = field(default_factory=dict)  # [tools.<name>] published to daemon for workers
    prompts: AgentPromptsConfig = field(default_factory=AgentPromptsConfig)
    skills: AgentSkillsConfig = field(default_factory=AgentSkillsConfig)
    config_dir: str = ""
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    mcp: ServerEndpoint = field(default_factory=ServerEndpoint)


@dataclass
class Problem:
    question: str = ""


def _server(raw: dict[str, Any] | None, default: ServerEndpoint) -> ServerEndpoint:
    if not raw:
        return default
    return ServerEndpoint(
        host=raw.get("host", default.host),
        port=int(raw.get("port", default.port)),
        api_key=str(raw.get("api_key", default.api_key) or "").strip(),
    )


def _config_dir(path: str | Path) -> Path:
    return Path(path).resolve().parent


def _resolve_runtime_path(raw_path: str) -> str:
    """Resolve a runtime path (DB, logs, artefacts, vector store) relative to cwd, not config dir."""
    resolved = Path(raw_path).expanduser()
    return str(resolved if resolved.is_absolute() else (Path.cwd() / resolved).resolve())


def _parse_logging(raw_logging: dict[str, Any]) -> LoggingConfig:
    return LoggingConfig(
        file=_resolve_runtime_path(raw_logging["file"]) if raw_logging.get("file") else None,
        level=raw_logging.get("level", "INFO"),
        audit_path=_resolve_runtime_path(raw_logging.get("audit_path", "audit.jsonl")),
    )


def _parse_difficulty_target(raw_diff: dict[str, Any], defaults: dict[str, int]) -> dict[str, int]:
    return {
        diff: max(0, int(raw_diff.get(diff, defaults[diff])))
        for diff in TASK_DIFFICULTIES
    }


def _parse_agent_type_target(raw_roles: dict[str, Any]) -> dict[str, int]:
    parsed: dict[str, int] = {}
    for k, v in raw_roles.items():
        key = str(k).strip().lower()
        if key:
            parsed[key] = max(0, int(v))
    return parsed


def _parse_prompts(raw: Any) -> AgentPromptsConfig:
    if not isinstance(raw, dict):
        return AgentPromptsConfig()
    defaults = AgentPromptsConfig()
    return AgentPromptsConfig(
        dir=str(raw.get("dir", defaults.dir) or defaults.dir),
        base_system_prompt=str(raw.get("base_system_prompt", "") or ""),
        base_system_prompt_file=str(raw.get("base_system_prompt_file", "") or ""),
        append_system_prompt=str(raw.get("append_system_prompt", "") or ""),
        append_system_prompt_file=str(raw.get("append_system_prompt_file", "") or ""),
    )


def _parse_skills(raw: Any) -> AgentSkillsConfig:
    if not isinstance(raw, dict):
        return AgentSkillsConfig()
    defaults = AgentSkillsConfig()
    return AgentSkillsConfig(
        dir=str(raw.get("dir", defaults.dir) or defaults.dir),
        global_skills=[str(x).strip() for x in (raw.get("global_skills") or []) if str(x).strip()],
        disabled_skills=[str(x).strip() for x in (raw.get("disabled_skills") or []) if str(x).strip()],
    )


def _parse_agent_types(raw_entries: Any, source_path: str | Path) -> list[AgentType]:
    agent_types: list[AgentType] = []
    for idx, raw in enumerate(raw_entries or []):
        if not isinstance(raw, dict) or not str(raw.get("id", "")).strip():
            raise ValueError(f"{source_path}: [[agent_types]] entry #{idx + 1} is missing required key 'id'")
        agent_id = str(raw["id"]).strip()
        agent_types.append(
            AgentType(
                id=agent_id,
                name=raw.get("name", agent_id),
                description=raw.get("description", ""),
                system_prompt=str(raw.get("system_prompt", "") or ""),
                tools=list(raw.get("tools", [])),
                skills=list(raw.get("skills", [])),
                system_prompt_file=str(raw.get("system_prompt_file", "") or ""),
                replace_base_prompt=bool(raw.get("replace_base_prompt", False)),
                disabled_skills=[str(x).strip() for x in (raw.get("disabled_skills") or []) if str(x).strip()],
                base_system_prompt=str(raw.get("base_system_prompt", "") or ""),
                append_system_prompt=str(raw.get("append_system_prompt", "") or ""),
            )
        )
    return agent_types


def _apply_orchestration_fields(cfg: EreborConfig | OrchestratorConfig, data: dict[str, Any]) -> None:
    cfg.max_followup_depth = int(data.get("max_followup_depth", cfg.max_followup_depth))
    if "max_requeues" in data:
        cfg.max_requeues = int(data["max_requeues"])
    cfg.escalate_on_requeue = bool(data.get("escalate_on_requeue", cfg.escalate_on_requeue))
    cfg.max_decomposition_tasks = int(data.get("max_decomposition_tasks", cfg.max_decomposition_tasks))
    cfg.max_decomposition_per_call = int(data.get("max_decomposition_per_call", cfg.max_decomposition_per_call))
    cfg.max_expansion_per_call = int(data.get("max_expansion_per_call", cfg.max_expansion_per_call))
    cfg.max_queued_tasks = int(data.get("max_queued_tasks", cfg.max_queued_tasks))
    cfg.max_decomposition_depth = int(data.get("max_decomposition_depth", cfg.max_decomposition_depth))
    cfg.allow_early_stop = bool(data.get("allow_early_stop", cfg.allow_early_stop))
    if isinstance(data.get("difficulty"), dict):
        cfg.difficulty_target = _parse_difficulty_target(data["difficulty"], cfg.difficulty_target)
    if isinstance(data.get("agent_type_target"), dict):
        parsed_roles = _parse_agent_type_target(data["agent_type_target"])
        if parsed_roles:
            cfg.agent_type_target = parsed_roles


def _resolve_ca_file(raw_path: str, config_dir: Path | None = None) -> str:
    """Resolve an optional CA bundle path (expands `~`; relative paths check config_dir first, then cwd)."""
    val = (raw_path or "").strip()
    if not val:
        return ""
    p = Path(val).expanduser()
    if p.is_absolute():
        return str(p)
    if config_dir is not None:
        cand = (config_dir / p).resolve()
        if cand.is_file():
            return str(cand)
        return str(cand)
    return str((Path.cwd() / p).resolve())


def load_erebor_config(path: str | Path) -> EreborConfig:
    data = tomllib.loads(Path(path).read_text())
    cfg = EreborConfig()
    cfg_dir = _config_dir(path)

    vdb = data.get("vector_db", {}) or {}
    cfg.vector_db_path = _resolve_runtime_path(vdb.get("path", cfg.vector_db_path))
    cfg.vector_chunk_chars = int(vdb.get("chunk_chars", cfg.vector_chunk_chars))
    cfg.vector_chunk_overlap = int(vdb.get("chunk_overlap", cfg.vector_chunk_overlap))
    cfg.vector_max_distance = float(vdb.get("max_distance", cfg.vector_max_distance))
    cfg.sqlite_path = _resolve_runtime_path(data.get("sqlite_path", cfg.sqlite_path))
    cfg.artefacts_path = _resolve_runtime_path(data.get("artefacts_path", cfg.artefacts_path))

    if "llm" in data:
        raw_llm = data["llm"]
        cfg.llm = parse_llm(raw_llm, config_dir=cfg_dir)
        if isinstance(raw_llm, dict):
            cfg.kg_llm = _parse_llm_override(cfg.llm, raw_llm.get("kg"), config_dir=cfg_dir)
    if "embeddings" in data:
        raw_emb = data["embeddings"]
        cfg.embeddings = EmbeddingsConfig(
            api_key=raw_emb.get("api_key", cfg.embeddings.api_key),
            base_url=raw_emb.get("base_url", cfg.embeddings.base_url),
            model_name=raw_emb.get("model_name", cfg.embeddings.model_name),
            timeout=float(raw_emb.get("timeout", cfg.embeddings.timeout)),
            ca_file=_resolve_ca_file(str(raw_emb.get("ca_file", "") or ""), config_dir=cfg_dir),
        )
    if not cfg.embeddings.api_key and cfg.llm.api_key:
        cfg.embeddings.api_key = cfg.llm.api_key
    if not cfg.embeddings.ca_file and cfg.llm.ca_file:
        cfg.embeddings.ca_file = cfg.llm.ca_file

    if "podman" in data:
        cfg.podman = parse_podman(data["podman"])
    if isinstance(data.get("paper"), dict):
        p = data["paper"]
        raw_temp = p.get("temperature", None)
        cfg.paper = PaperConfig(
            max_turns=max(1, int(p.get("max_turns", cfg.paper.max_turns))),
            kg_hops=max(1, min(5, int(p.get("kg_hops", cfg.paper.kg_hops)))),
            thread_num=max(1, min(32, int(p.get("thread_num", cfg.paper.thread_num)))),
            temperature=float(raw_temp) if raw_temp is not None else None,
            outline_passes=max(1, min(5, int(p.get("outline_passes", cfg.paper.outline_passes)))),
            max_output_tokens=max(1024, int(p.get("max_output_tokens", cfg.paper.max_output_tokens))),
        )
    elif "paper_max_turns" in data:
        cfg.paper = PaperConfig(max_turns=max(1, int(data["paper_max_turns"])))

    if "budget" in data:
        raw_budget = data["budget"]
        cfg.budget = BudgetConfig(
            max_tokens=int(raw_budget.get("max_tokens", 0)),
            max_money=float(raw_budget.get("max_money", 0.0)),
        )

    if "pricing" in data:
        cfg.pricing = parse_pricing(data["pricing"])

    cfg.lease_ttl_seconds = float(data.get("lease_ttl_seconds", cfg.lease_ttl_seconds))
    cfg.orchestrator_stale_seconds = float(data.get("orchestrator_stale_seconds", cfg.orchestrator_stale_seconds))
    _apply_orchestration_fields(cfg, data)

    if "logging" in data:
        cfg.logging = _parse_logging(data["logging"])

    if "dashboard" in data:
        cfg.dashboard = _server(data["dashboard"], cfg.dashboard)
    if "mcp" in data:
        cfg.mcp = _server(data["mcp"], cfg.mcp)
    if not cfg.mcp.api_key:
        cfg.mcp.api_key = os.environ.get("EREBOR_MCP_API_KEY", "").strip()

    return cfg


def parse_llm(raw: dict[str, Any], *, config_dir: Path | None = None) -> LLMConfig:
    defaults = LLMConfig()
    max_output = int(raw.get("max_output_tokens", defaults.max_output_tokens))
    if "max_input_tokens" in raw:
        max_input = int(raw["max_input_tokens"])
    elif "context_length" in raw and int(raw["context_length"]) > 0:
        max_input = max(0, int(raw["context_length"]) - max_output)
    else:
        max_input = defaults.max_input_tokens
    return LLMConfig(
        api_key=raw.get("api_key", defaults.api_key),
        base_url=raw.get("base_url", defaults.base_url),
        model=raw.get("model", defaults.model),
        timeout=float(raw.get("timeout", defaults.timeout)),
        max_retries=int(raw.get("max_retries", defaults.max_retries)),
        max_input_tokens=max_input,
        max_output_tokens=max_output,
        temperature=float(raw.get("temperature", defaults.temperature)),
        reasoning_effort=str(raw.get("reasoning_effort", defaults.reasoning_effort) or "").strip(),
        ca_file=_resolve_ca_file(str(raw.get("ca_file", defaults.ca_file) or ""), config_dir=config_dir),
    )


def _parse_llm_override(
    base: LLMConfig,
    sub: Any,
    *,
    config_dir: Path | None = None,
) -> LLMConfig | None:
    """Parse a sub-section (`[llm.<name>]` / `[<role>.llm]`) inheriting unset fields from `base`."""
    if not isinstance(sub, dict):
        return None
    merged = {**asdict(base), **sub}
    if "context_length" in sub and "max_input_tokens" not in sub:
        merged.pop("max_input_tokens", None)
    return parse_llm(merged, config_dir=config_dir)


def validate_podman_image(image: str, *, key: str = "") -> str:
    """Strip outer whitespace and reject container image references containing internal whitespace."""
    cleaned = str(image or "").strip()
    if cleaned and any(ch.isspace() for ch in cleaned):
        label = f" for {key!r}" if key else ""
        raise ValueError(
            f"Invalid [podman.images] reference{label}: {image!r} contains whitespace."
        )
    return cleaned


def parse_podman(raw: dict[str, Any]) -> PodmanConfig:
    if not isinstance(raw, dict):
        return PodmanConfig()
    defaults = PodmanConfig()
    raw_images = raw.get("images", {}) or {}
    images: dict[str, str] = {}
    for k, v in raw_images.items():
        k_clean = str(k).strip()
        v_clean = validate_podman_image(str(v or ""), key=k_clean)
        if k_clean and v_clean:
            images[k_clean] = v_clean
    timeouts: dict[str, int] = {}
    base_timeout = defaults.timeout
    raw_timeout = raw.get("timeout", defaults.timeout)
    if isinstance(raw_timeout, dict):
        if "default" in raw_timeout and raw_timeout["default"] is not None:
            base_timeout = max(1, int(raw_timeout["default"]))
        for diff in TASK_DIFFICULTIES:
            if diff in raw_timeout and raw_timeout[diff] is not None and int(raw_timeout[diff]) > 0:
                timeouts[diff] = int(raw_timeout[diff])
    elif raw_timeout is not None:
        base_timeout = max(1, int(raw_timeout))
    raw_timeouts = raw.get("timeouts")
    if isinstance(raw_timeouts, dict):
        if "default" in raw_timeouts and raw_timeouts["default"] is not None:
            base_timeout = max(1, int(raw_timeouts["default"]))
        for diff in TASK_DIFFICULTIES:
            if diff in raw_timeouts and raw_timeouts[diff] is not None and int(raw_timeouts[diff]) > 0:
                timeouts[diff] = int(raw_timeouts[diff])
    return PodmanConfig(
        images=images,
        run_flags=[str(f).strip() for f in (raw.get("run_flags", []) or []) if str(f or "").strip()],
        timeout=base_timeout,
        timeouts=timeouts,
    )


def parse_pricing(raw: dict[str, Any]) -> dict[str, tuple[float, float]]:
    out: dict[str, tuple[float, float]] = {}
    if not isinstance(raw, dict):
        return out
    for model, costs in raw.items():
        if isinstance(costs, dict):
            out[str(model)] = (float(costs.get("input", 0.0)), float(costs.get("output", 0.0)))
    return out


def load_problem(path: str | Path) -> Problem:
    """Load and validate `problem.toml`, raising FileNotFoundError or ValueError with a clear reason on failure."""
    p = Path(path).expanduser()
    if not p.is_file():
        raise FileNotFoundError(f"Problem file not found: {p}")
    try:
        raw_text = p.read_text(encoding="utf-8")
    except OSError as exc:
        raise ValueError(f"Cannot read problem file {p}: {exc}") from exc
    try:
        data = tomllib.loads(raw_text)
    except tomllib.TOMLDecodeError as exc:
        raise ValueError(
            f"Invalid TOML syntax in problem file {p}: {exc}. "
            'Expected a TOML file with a root-level string key: question = "..."'
        ) from exc

    if "question" not in data:
        nested = next((k for k, v in data.items() if isinstance(v, dict) and "question" in v), None)
        if nested is not None:
            raise ValueError(
                f"Invalid problem file {p}: 'question' is nested inside section '[{nested}]'. "
                'Move `question = "..."` to the root level above any [section] headers.'
            )
        raise ValueError(
            f"Invalid problem file {p}: missing required root-level key 'question' "
            '(expected: question = "...").'
        )

    raw_q = data["question"]
    if not isinstance(raw_q, str):
        raise ValueError(
            f"Invalid problem file {p}: 'question' must be a string, got {type(raw_q).__name__}."
        )
    if not raw_q.strip():
        raise ValueError(f"Invalid problem file {p}: 'question' cannot be empty.")
    return Problem(question=raw_q)


def load_orchestrator_config(path: str | Path) -> OrchestratorConfig:
    """Load `orchestrator.toml` (or legacy `erebor.toml`) into an OrchestratorConfig."""
    data = tomllib.loads(Path(path).read_text())
    cfg = OrchestratorConfig()
    cfg.config_dir = str(_config_dir(path))

    if "mcp" in data:
        cfg.mcp = _server(data["mcp"], cfg.mcp)
    if data.get("daemon_endpoint"):
        cfg.daemon_endpoint = str(data["daemon_endpoint"])
    elif "mcp" in data:
        cfg.daemon_endpoint = f"http://{cfg.mcp.host}:{cfg.mcp.port}/mcp"
    cfg.daemon_api_key = (
        str(data.get("daemon_api_key") or "").strip()
        or cfg.mcp.api_key
        or os.environ.get("EREBOR_MCP_API_KEY", "").strip()
    )

    cfg.poll_interval = float(data.get("poll_interval", cfg.poll_interval))
    cfg.max_concurrent_judgements = max(1, int(data.get("max_concurrent_judgements", cfg.max_concurrent_judgements)))

    cfg_dir = _config_dir(path)
    if "llm" in data:
        raw_llm = data["llm"]
        cfg.llm = parse_llm(raw_llm, config_dir=cfg_dir)
        for diff in TASK_DIFFICULTIES:
            override = _parse_llm_override(cfg.llm, raw_llm.get(diff), config_dir=cfg_dir)
            if override is not None:
                cfg.llm_by_difficulty[diff] = override
    def _parse_role_llm(section_name: str) -> LLMConfig | None:
        raw_sec = data.get(section_name)
        return _parse_llm_override(cfg.llm, raw_sec.get("llm") if isinstance(raw_sec, dict) else None, config_dir=cfg_dir)

    cfg.verifier_llm = _parse_role_llm("verifier")
    cfg.planner_llm = _parse_role_llm("planner")
    if "pricing" in data:
        cfg.pricing = parse_pricing(data["pricing"])

    _apply_orchestration_fields(cfg, data)
    cfg.agent_types = _parse_agent_types(data.get("agent_types", []), path)
    cfg.tools = parse_tools(data.get("tools", {}) or {}, config_dir=_config_dir(path))
    if "prompts" in data:
        cfg.prompts = _parse_prompts(data["prompts"])
    if "skills" in data:
        cfg.skills = _parse_skills(data["skills"])

    if "logging" in data:
        cfg.logging = _parse_logging(data["logging"])

    return cfg


def serialize_llm_by_difficulty(llm_map: dict[str, LLMConfig] | None) -> dict[str, dict[str, Any]]:
    """Serialize per-difficulty LLMConfig map to JSON-safe dicts for daemon syncing."""
    out: dict[str, dict[str, Any]] = {}
    for diff, lcfg in (llm_map or {}).items():
        d = normalize_difficulty(str(diff))
        if isinstance(lcfg, LLMConfig):
            out[d] = asdict(lcfg)
    return out


def deserialize_llm_by_difficulty(
    raw: dict[str, dict[str, Any]] | None,
    *,
    fallback_llm: LLMConfig | None = None,
) -> dict[str, LLMConfig]:
    """Reconstruct per-difficulty LLMConfig map from daemon-synced dicts."""
    out: dict[str, LLMConfig] = {}
    if not isinstance(raw, dict):
        return out
    base = asdict(fallback_llm) if isinstance(fallback_llm, LLMConfig) else {}
    for diff, item in raw.items():
        if not isinstance(item, dict):
            continue
        d = normalize_difficulty(str(diff))
        merged = dict(base)
        for k, v in item.items():
            # Preserve fallback api_key/base_url if the synced entry left them blank
            if k in ("api_key", "base_url") and not str(v or "").strip() and merged.get(k):
                continue
            merged[k] = v
        out[d] = parse_llm(merged)
    return out


def load_agent_config(path: str | Path) -> AgentConfig:
    data = tomllib.loads(Path(path).read_text())
    cfg = AgentConfig()
    cfg.config_dir = str(_config_dir(path))

    if "llm" in data:
        cfg_dir = _config_dir(path)
        raw_llm = data["llm"]
        cfg.llm = parse_llm(raw_llm, config_dir=cfg_dir)
        for diff in TASK_DIFFICULTIES:
            override = _parse_llm_override(cfg.llm, raw_llm.get(diff), config_dir=cfg_dir)
            if override is not None:
                cfg.llm_by_difficulty[diff] = override

    if "podman" in data:
        cfg.podman = parse_podman(data["podman"])

    cfg.agent_types = _parse_agent_types(data.get("agent_types", []), path)

    cfg.max_loop_iterations = int(data.get("max_loop_iterations", cfg.max_loop_iterations))
    raw_mtt = data.get("max_tool_turns", cfg.max_tool_turns)
    if isinstance(raw_mtt, dict):
        if "default" in raw_mtt and raw_mtt["default"] is not None:
            cfg.max_tool_turns = int(raw_mtt["default"])
        for diff in TASK_DIFFICULTIES:
            if diff in raw_mtt and raw_mtt[diff] is not None:
                val = int(raw_mtt[diff])
                if val > 0:
                    cfg.max_tool_turns_by_difficulty[diff] = val
    else:
        cfg.max_tool_turns = int(raw_mtt)
    cfg.stream_transcript = bool(data.get("stream_transcript", cfg.stream_transcript))
    cfg.tools = parse_tools(data.get("tools", {}) or {}, config_dir=_config_dir(path))
    cfg.daemon_endpoint = data.get("daemon_endpoint", cfg.daemon_endpoint)
    cfg.daemon_api_key = (
        str(data.get("daemon_api_key") or "").strip()
        or os.environ.get("EREBOR_MCP_API_KEY", "").strip()
    )
    cfg.workdir = data.get("workdir", cfg.workdir)
    cfg.allowed_types = [str(x).strip().lower() for x in (data.get("allowed_types") or []) if str(x).strip()]
    cfg.allowed_difficulties = [
        normalize_difficulty(str(x)) for x in (data.get("allowed_difficulties") or []) if str(x).strip()
    ]

    if "pricing" in data:
        cfg.pricing = parse_pricing(data["pricing"])

    return cfg


def parse_tools(raw: dict[str, Any], *, config_dir: Path | None = None) -> dict[str, ToolConfig]:
    """Parse the `[tools.<name>]` section of agent.toml into ToolConfig objects (`builtin`, `http`, or `mcp`)."""
    out: dict[str, ToolConfig] = {}
    if not isinstance(raw, dict):
        return out
    for name, block in raw.items():
        if not isinstance(block, dict):
            continue
        tc = ToolConfig(name=str(name))
        tc.type = str(block.get("type", "builtin") or "builtin").strip().lower()
        tc.description = str(block.get("description", "") or "").strip()
        tc.method = str(block.get("method", "GET")).upper()
        tc.url = str(block.get("url", "") or "").strip()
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
        if tc.type == "mcp":
            tc.command = str(block.get("command", "") or "").strip()
            raw_transport = str(block.get("transport", "") or "").strip().lower()
            if not raw_transport:
                raw_transport = "stdio" if (tc.command and not tc.url) else "http"
            if raw_transport not in ("http", "stdio"):
                raise ValueError(
                    f"[tools.{name}]: unsupported MCP transport {raw_transport!r} (expected 'http' or 'stdio')"
                )
            if raw_transport == "http" and not tc.url:
                raise ValueError(f"[tools.{name}]: type='mcp' with transport='http' requires a non-empty 'url'")
            if raw_transport == "stdio" and not tc.command:
                raise ValueError(f"[tools.{name}]: type='mcp' with transport='stdio' requires a non-empty 'command'")
            tc.transport = raw_transport
            tc.ca_file = _resolve_ca_file(str(block.get("ca_file", "") or ""), config_dir=config_dir)
            tc.args = [str(a) for a in (block.get("args") or [])]
            tc.env = {str(k): str(v) for k, v in (block.get("env") or {}).items()}
            tc.cwd = str(block.get("cwd", "") or "").strip()
            tc.timeout = float(block.get("timeout", 30.0))
            tc.allowed_types = [str(x).strip().lower() for x in (block.get("allowed_types") or []) if str(x).strip()]
            tc.include_tools = [str(x).strip() for x in (block.get("include_tools") or []) if str(x).strip()]
            tc.exclude_tools = [str(x).strip() for x in (block.get("exclude_tools") or []) if str(x).strip()]
        out[str(name)] = tc
    return out


def serialize_tools(tools: dict[str, ToolConfig] | None) -> dict[str, dict[str, Any]]:
    """Serialize `ToolConfig` entries into plain JSON-safe dicts for daemon syncing."""
    out: dict[str, dict[str, Any]] = {}
    for name, tc in (tools or {}).items():
        d = asdict(tc)
        d.pop("name", None)
        out[str(name)] = d
    return out