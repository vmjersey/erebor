from __future__ import annotations

import pytest

from erebor.config import load_agent_config, load_problem, load_erebor_config

EREBOR_TOML = """
vector_db = { path = "vs" }
sqlite_path = "db.sqlite"
orchestrator_agent_max = 5
max_requeues = 2
orchestrator_stale_seconds = 30

[llm]
api_key = "sk-test"
base_url = "http://localhost:9999/v1"
model = "gpt-test"

[embeddings]
api_key = "sk-test"
base_url = "http://localhost:9999/v1"
model_name = "embed-test"

[budget]
max_tokens = 100000
max_money = 0.5

[pricing."gpt-test"]
input = 2.0
output = 8.0

[logging]
level = "DEBUG"
audit_path = "audit.jsonl"

[mcp]
host = "127.0.0.1"
port = 9001

[dashboard]
host = "127.0.0.1"
port = 9002
"""


def test_load_erebor_config(tmp_path):
    p = tmp_path / "erebor.toml"
    p.write_text(EREBOR_TOML)
    cfg = load_erebor_config(p)
    assert cfg.llm.model == "gpt-test"
    assert cfg.llm.api_key == "sk-test"
    assert cfg.embeddings.model_name == "embed-test"
    assert cfg.budget.max_tokens == 100000
    assert cfg.budget.max_money == 0.5
    assert cfg.max_requeues == 2
    assert cfg.orchestrator_stale_seconds == 30
    assert cfg.pricing["gpt-test"] == (2.0, 8.0)
    assert cfg.mcp.port == 9001
    assert cfg.dashboard.port == 9002
    assert cfg.logging.level == "DEBUG"


def test_load_agent_config(tmp_path):
    toml = """
max_loop_iterations = 4
daemon_endpoint = "http://127.0.0.1:9001/mcp"

[llm]
api_key = "sk-agent"
model = "gpt-agent"

[pricing."gpt-agent"]
input = 1.25
output = 5.0

[[agent_types]]
id = "research"
name = "Research"
description = "web research"
system_prompt = "you research"
tools = ["web_search"]
"""
    p = tmp_path / "agent.toml"
    p.write_text(toml)
    cfg = load_agent_config(p)
    assert cfg.max_loop_iterations == 4
    assert cfg.agent_types[0].id == "research"
    assert cfg.agent_types[0].tools == ["web_search"]
    assert cfg.pricing["gpt-agent"] == (1.25, 5.0)


def test_load_agent_config_llm_by_difficulty(tmp_path):
    toml = """
[llm]
api_key = "sk-base"
base_url = "https://base.example/v1"
model = "base-model"
timeout = 45

[llm.easy]
model = "fast-model"

[llm.hard]
model = "strong-model"
timeout = 180
"""
    p = tmp_path / "agent.toml"
    p.write_text(toml)
    cfg = load_agent_config(p)
    assert cfg.llm_for_difficulty("easy").model == "fast-model"
    assert cfg.llm_for_difficulty("easy").api_key == "sk-base"
    assert cfg.llm_for_difficulty("easy").timeout == 45.0
    assert cfg.llm_for_difficulty("medium").model == "base-model"
    assert cfg.llm_for_difficulty("hard").model == "strong-model"
    assert cfg.llm_for_difficulty("hard").timeout == 180.0
    assert cfg.llm_for_difficulty("hard").base_url == "https://base.example/v1"


def test_load_erebor_config_difficulty_target(tmp_path):
    p = tmp_path / "erebor.toml"
    p.write_text("[difficulty]\neasy = 65\nmedium = 25\nhard = 10\n")
    cfg = load_erebor_config(p)
    assert cfg.difficulty_target == {"easy": 65, "medium": 25, "hard": 10}


def test_load_orchestrator_config_agent_type_target(tmp_path):
    from erebor.config import load_orchestrator_config

    p = tmp_path / "orchestrator.toml"
    p.write_text(
        "[agent_type_target]\n"
        "research = 35\n"
        "planner = 25\n"
        "code = 15\n"
        "extraction = 10\n"
        "reviewer = 10\n"
        "editor = 5\n"
    )
    cfg = load_orchestrator_config(p)
    assert cfg.agent_type_target == {
        "research": 35,
        "planner": 25,
        "code": 15,
        "extraction": 10,
        "reviewer": 10,
        "editor": 5,
    }


def test_load_orchestrator_config_standalone_and_legacy(tmp_path):
    from erebor.config import load_orchestrator_config
    from erebor.orchestrator import Orchestrator

    p = tmp_path / "orchestrator.toml"
    p.write_text(
        'daemon_endpoint = "http://127.0.0.1:9123/mcp"\n'
        "poll_interval = 0.5\n"
        "max_concurrent_judgements = 6\n"
        "max_requeues = 4\n"
        "escalate_on_requeue = false\n"
        "[llm]\n"
        'api_key = "sk-orch"\n'
        'model = "strong-judge"\n'
        "[difficulty]\n"
        "easy = 60\nmedium = 25\nhard = 15\n"
    )
    cfg = load_orchestrator_config(p)
    assert cfg.daemon_endpoint == "http://127.0.0.1:9123/mcp"
    assert cfg.poll_interval == 0.5
    assert cfg.max_concurrent_judgements == 6
    assert cfg.max_requeues == 4
    assert cfg.escalate_on_requeue is False
    assert cfg.llm.model == "strong-judge"
    assert cfg.difficulty_target == {"easy": 60, "medium": 25, "hard": 15}
    orch = Orchestrator(cfg)
    assert orch.url == "http://127.0.0.1:9123/mcp"
    assert orch.poll == 0.5
    assert orch.max_concurrent_judgements == 6
    assert orch._next_difficulty("easy") == "easy"

    # Legacy erebor.toml with [mcp] section also works
    legacy = tmp_path / "erebor.toml"
    legacy.write_text('[mcp]\nhost = "127.0.0.1"\nport = 8765\n')
    lcfg = load_orchestrator_config(legacy)
    assert lcfg.daemon_endpoint == "http://127.0.0.1:8765/mcp"


def test_load_problem(tmp_path):
    p = tmp_path / "problem.toml"
    p.write_text('question = "Is GNN the right tool for tabular data?"\n')
    prob = load_problem(p)
    assert prob.question == "Is GNN the right tool for tabular data?"


def test_load_problem_validation_errors(tmp_path):
    # Missing file
    with pytest.raises(FileNotFoundError, match="Problem file not found"):
        load_problem(tmp_path / "missing.toml")

    # Invalid TOML syntax (e.g., plain text)
    bad = tmp_path / "bad.toml"
    bad.write_text("Just a plain text question without TOML syntax\n")
    with pytest.raises(ValueError, match="Invalid TOML syntax"):
        load_problem(bad)

    # Missing question key
    missing_key = tmp_path / "unused.toml"
    missing_key.write_text("[unused]\n")
    with pytest.raises(ValueError, match="missing required root-level key 'question'"):
        load_problem(missing_key)

    # Question nested inside a section
    nested = tmp_path / "nested.toml"
    nested.write_text('[meta]\nquestion = "Nested?"\n')
    with pytest.raises(ValueError, match="nested inside section"):
        load_problem(nested)

    # Non-string question
    non_str = tmp_path / "nonstr.toml"
    non_str.write_text("question = 123\n")
    with pytest.raises(ValueError, match="must be a string"):
        load_problem(non_str)

    # Empty question
    empty_q = tmp_path / "empty.toml"
    empty_q.write_text('question = "   "\n')
    with pytest.raises(ValueError, match="cannot be empty"):
        load_problem(empty_q)


def test_parse_llm_and_embeddings_preserve_defaults(tmp_path):
    p = tmp_path / "erebor.toml"
    p.write_text("[llm]\napi_key = \"sk-only\"\n\n[embeddings]\napi_key = \"sk-emb\"\n")
    cfg = load_erebor_config(p)
    assert cfg.llm.api_key == "sk-only"
    assert cfg.llm.base_url == "https://api.openai.com/v1"
    assert cfg.llm.model == "gpt-4o-mini"
    assert cfg.llm.max_output_tokens == 8192
    assert cfg.embeddings.api_key == "sk-emb"
    assert cfg.embeddings.base_url == "https://api.openai.com/v1"
    assert cfg.embeddings.model_name == "text-embedding-3-small"


def test_agent_config_defaults_and_podman(tmp_path):
    p = tmp_path / "agent.toml"
    p.write_text(
        "[llm]\napi_key = \"sk-a\"\n\n"
        "[podman]\nrun_flags = [\"--network=none\"]\n\n"
        "[podman.images]\ncode = \"python:3.12-alpine\"\n"
    )
    cfg = load_agent_config(p)
    assert cfg.daemon_endpoint == "http://127.0.0.1:8000/mcp"
    assert cfg.llm.max_output_tokens == 8192
    assert cfg.podman.run_flags == ["--network=none"]
    assert cfg.podman.images["code"] == "python:3.12-alpine"


def test_task_state_and_run_status_enums():
    from erebor.config import EREBOR_STATES, RunStatus, TaskState, parse_podman, parse_pricing

    assert TaskState.QUEUED == "queued"
    assert RunStatus.RUNNING == "running"
    assert EREBOR_STATES == {s.value for s in TaskState}
    assert parse_podman({"run_flags": ["--rm"], "images": {"default": "img"}}).images["default"] == "img"
    assert parse_pricing({"m": {"input": 0.5, "output": 1.5}}) == {"m": (0.5, 1.5)}


def test_repo_orchestrator_toml_owns_agent_types_and_search_tools():
    from pathlib import Path
    from erebor.config import load_orchestrator_config

    root = Path(__file__).resolve().parent.parent
    ocfg = load_orchestrator_config(root / "configs" / "orchestrator.toml")
    by_id = {t.id: t for t in ocfg.agent_types}
    for role in ("research", "reviewer", "extraction"):
        assert "web_search" in by_id[role].tools
        assert "arxiv_search" in by_id[role].tools
        assert "fetch_arxiv" in by_id[role].tools
    acfg = load_agent_config(root / "configs" / "agent.toml")
    assert acfg.agent_types == []


def test_relative_paths_resolve_against_cwd_not_config_subdir(tmp_path, monkeypatch):
    run_dir = tmp_path / "run04"
    cfg_dir = run_dir / "configs"
    cfg_dir.mkdir(parents=True)
    p = cfg_dir / "erebor.toml"
    p.write_text(
        'sqlite_path = "./erebor.db"\n'
        'artefacts_path = "./artefacts"\n'
        '[vector_db]\npath = "./vector_store"\n'
        '[logging]\nfile = "daemon.log"\naudit_path = "audit.jsonl"\n'
    )
    monkeypatch.chdir(run_dir)
    cfg = load_erebor_config(p)
    assert cfg.sqlite_path == str(run_dir / "erebor.db")
    assert cfg.artefacts_path == str(run_dir / "artefacts")
    assert cfg.vector_db_path == str(run_dir / "vector_store")
    assert cfg.logging.file == str(run_dir / "daemon.log")
    assert cfg.logging.audit_path == str(run_dir / "audit.jsonl")


def test_embeddings_api_key_falls_back_to_llm_api_key(tmp_path):
    p = tmp_path / "erebor.toml"
    p.write_text('[llm]\napi_key = "sk-shared"\n\n[embeddings]\nmodel_name = "text-embedding-3-small"\n')
    cfg = load_erebor_config(p)
    assert cfg.embeddings.api_key == "sk-shared"


def test_agent_types_missing_id_raises_contextual_value_error(tmp_path):
    import pytest
    from erebor.config import load_orchestrator_config

    p = tmp_path / "orchestrator.toml"
    p.write_text('[[agent_types]]\nname = "No ID"\n')
    with pytest.raises(ValueError, match="missing required key 'id'"):
        load_orchestrator_config(p)


def test_llm_max_input_tokens_and_context_length(tmp_path):
    from erebor.config import LLMConfig, load_orchestrator_config

    # Default context_length is max_input_tokens + max_output_tokens
    default_cfg = LLMConfig()
    assert default_cfg.max_input_tokens == 128000
    assert default_cfg.max_output_tokens == 8192
    assert default_cfg.context_length == 128000 + 8192

    # Explicit max_input_tokens + max_output_tokens in orchestrator.toml
    o = tmp_path / "orchestrator.toml"
    o.write_text("[llm]\nmax_input_tokens = 100000\nmax_output_tokens = 32768\n")
    ocfg = load_orchestrator_config(o)
    assert ocfg.llm.max_input_tokens == 100000
    assert ocfg.llm.max_output_tokens == 32768
    assert ocfg.llm.context_length == 132768

    # Agent config with per-difficulty overrides (inheriting & overriding)
    a = tmp_path / "agent.toml"
    a.write_text(
        "[llm]\nmax_input_tokens = 64000\nmax_output_tokens = 8192\n\n"
        "[llm.easy]\nmax_input_tokens = 24000\nmax_output_tokens = 4096\n\n"
        "[llm.hard]\nmax_output_tokens = 16384\n\n"
        "[llm.medium]\ncontext_length = 40000\n"
    )
    acfg = load_agent_config(a)
    assert acfg.llm.context_length == 72192
    assert acfg.llm_for_difficulty("easy").max_input_tokens == 24000
    assert acfg.llm_for_difficulty("easy").context_length == 28096
    assert acfg.llm_for_difficulty("hard").max_input_tokens == 64000
    assert acfg.llm_for_difficulty("hard").context_length == 64000 + 16384
    assert acfg.llm_for_difficulty("medium").max_input_tokens == 40000 - 8192
    assert acfg.llm_for_difficulty("medium").context_length == 40000


def test_mcp_api_key_config_and_env_fallback(tmp_path, monkeypatch):
    from erebor.config import load_orchestrator_config

    monkeypatch.delenv("EREBOR_MCP_API_KEY", raising=False)

    # 1. Explicit api_key in erebor.toml [mcp] and daemon_api_key in orchestrator.toml / agent.toml
    e = tmp_path / "erebor.toml"
    e.write_text('[mcp]\nhost = "127.0.0.1"\nport = 8000\napi_key = "secret-daemon"\n')
    ecfg = load_erebor_config(e)
    assert ecfg.mcp.api_key == "secret-daemon"
    # Legacy erebor.toml loaded by orchestrator inherits [mcp].api_key
    assert load_orchestrator_config(e).daemon_api_key == "secret-daemon"

    o = tmp_path / "orchestrator.toml"
    o.write_text('daemon_endpoint = "http://127.0.0.1:8000/mcp"\ndaemon_api_key = "secret-orch"\n')
    assert load_orchestrator_config(o).daemon_api_key == "secret-orch"

    a = tmp_path / "agent.toml"
    a.write_text('daemon_endpoint = "http://127.0.0.1:8000/mcp"\ndaemon_api_key = "secret-agent"\n')
    assert load_agent_config(a).daemon_api_key == "secret-agent"

    # 2. EREBOR_MCP_API_KEY env var fallback when omitted from TOML
    monkeypatch.setenv("EREBOR_MCP_API_KEY", "env-secret")
    e2 = tmp_path / "erebor2.toml"
    e2.write_text('[mcp]\nport = 8000\n')
    o2 = tmp_path / "orch2.toml"
    o2.write_text('daemon_endpoint = "http://127.0.0.1:8000/mcp"\n')
    a2 = tmp_path / "agent2.toml"
    a2.write_text('daemon_endpoint = "http://127.0.0.1:8000/mcp"\n')
    assert load_erebor_config(e2).mcp.api_key == "env-secret"
    assert load_orchestrator_config(o2).daemon_api_key == "env-secret"
    assert load_agent_config(a2).daemon_api_key == "env-secret"


def test_paper_max_turns_config(tmp_path):
    p_default = tmp_path / "default.toml"
    p_default.write_text("[mcp]\nport = 8000\n")
    default_paper = load_erebor_config(p_default).paper
    assert default_paper.max_turns == 30
    assert default_paper.kg_hops == 2
    assert default_paper.thread_num == 4
    assert default_paper.temperature is None
    assert default_paper.outline_passes == 2
    assert default_paper.max_output_tokens == 16384

    p_custom = tmp_path / "custom.toml"
    p_custom.write_text(
        "[paper]\n"
        "max_turns = 75\n"
        "kg_hops = 3\n"
        "thread_num = 8\n"
        "temperature = 0.25\n"
        "outline_passes = 4\n"
        "max_output_tokens = 65286\n"
    )
    custom_paper = load_erebor_config(p_custom).paper
    assert custom_paper.max_turns == 75
    assert custom_paper.kg_hops == 3
    assert custom_paper.thread_num == 8
    assert custom_paper.temperature == 0.25
    assert custom_paper.outline_passes == 4
    assert custom_paper.max_output_tokens == 65286

    p_clamped = tmp_path / "clamped.toml"
    p_clamped.write_text(
        "[paper]\n"
        "max_turns = 0\n"
        "kg_hops = 99\n"
        "thread_num = 0\n"
        "outline_passes = 10\n"
        "max_output_tokens = 100\n"
    )
    clamped_paper = load_erebor_config(p_clamped).paper
    assert clamped_paper.max_turns == 1
    assert clamped_paper.kg_hops == 5
    assert clamped_paper.thread_num == 1
    assert clamped_paper.outline_passes == 5
    assert clamped_paper.max_output_tokens == 1024


def test_agent_max_tool_turns_by_difficulty(tmp_path):
    # Scalar fallback
    a1 = tmp_path / "agent1.toml"
    a1.write_text("max_loop_iterations = 8\nmax_tool_turns = 25\n")
    c1 = load_agent_config(a1)
    assert c1.max_tool_turns_for_difficulty("easy") == 25
    assert c1.max_tool_turns_for_difficulty("medium") == 25
    assert c1.max_tool_turns_for_difficulty("hard") == 25

    # Dedicated [max_tool_turns] table
    a2 = tmp_path / "agent2.toml"
    a2.write_text(
        "max_loop_iterations = 6\n\n"
        "[max_tool_turns]\n"
        "default = 20\n"
        "easy = 10\n"
        "hard = 50\n"
    )
    c2 = load_agent_config(a2)
    assert c2.max_tool_turns_for_difficulty("easy") == 10
    assert c2.max_tool_turns_for_difficulty("medium") == 20
    assert c2.max_tool_turns_for_difficulty("hard") == 50


def test_podman_timeouts_by_difficulty(tmp_path):
    p = tmp_path / "erebor.toml"
    p.write_text(
        "[podman]\n"
        "timeout = 120\n\n"
        "[podman.timeouts]\n"
        "easy = 60\n"
        "hard = 420\n"
    )
    cfg = load_erebor_config(p)
    assert cfg.podman.timeout == 120
    assert cfg.podman.timeout_for_difficulty("easy") == 60
    assert cfg.podman.timeout_for_difficulty("medium") == 120
    assert cfg.podman.timeout_for_difficulty("hard") == 420


def test_podman_image_validation_strips_outer_and_rejects_internal_whitespace(tmp_path):
    p_ok = tmp_path / "ok.toml"
    p_ok.write_text(
        '[podman.images]\n'
        'default = "  localhost/erebor-sandbox:latest  "\n'
    )
    cfg = load_erebor_config(p_ok)
    assert cfg.podman.images["default"] == "localhost/erebor-sandbox:latest"

    p_bad = tmp_path / "bad.toml"
    p_bad.write_text(
        '[podman.images]\n'
        'code = "localhost/erebor sandbox:latest"\n'
    )
    with pytest.raises(ValueError, match="contains whitespace"):
        load_erebor_config(p_bad)


def test_orchestrator_verifier_llm_config(tmp_path):
    from erebor.config import load_orchestrator_config

    # Omitted -> None
    o1 = tmp_path / "orch1.toml"
    o1.write_text(
        '[llm]\n'
        'api_key = "sk-main"\n'
        'base_url = "https://openrouter.ai/api/v1"\n'
        'model = "main-model"\n'
        'timeout = 180\n'
    )
    c1 = load_orchestrator_config(o1)
    assert c1.verifier_llm is None

    # Configured [verifier.llm] inherits api_key & base_url while overriding model/settings
    o2 = tmp_path / "orch2.toml"
    o2.write_text(
        '[llm]\n'
        'api_key = "sk-main"\n'
        'base_url = "https://openrouter.ai/api/v1"\n'
        'model = "main-model"\n'
        'temperature = 0.7\n'
        'timeout = 180\n'
        'max_output_tokens = 16384\n\n'
        '[verifier.llm]\n'
        'model = "verifier-pro"\n'
        'temperature = 0.1\n'
        'reasoning_effort = "high"\n'
        'timeout = 420\n'
        'max_output_tokens = 8192\n'
    )
    c2 = load_orchestrator_config(o2)
    assert c2.verifier_llm is not None
    assert c2.verifier_llm.api_key == "sk-main"
    assert c2.verifier_llm.base_url == "https://openrouter.ai/api/v1"
    assert c2.verifier_llm.model == "verifier-pro"
    assert c2.verifier_llm.temperature == 0.1
    assert c2.verifier_llm.reasoning_effort == "high"
    assert c2.verifier_llm.timeout == 420
    assert c2.verifier_llm.max_output_tokens == 8192

    # Can also override api_key and base_url independently
    o3 = tmp_path / "orch3.toml"
    o3.write_text(
        '[llm]\n'
        'api_key = "sk-main"\n'
        'base_url = "https://openrouter.ai/api/v1"\n'
        'model = "main-model"\n\n'
        '[verifier.llm]\n'
        'api_key = "sk-verifier"\n'
        'base_url = "https://api.openai.com/v1"\n'
        'model = "gpt-5"\n'
    )
    c3 = load_orchestrator_config(o3)
    assert c3.verifier_llm is not None
    assert c3.verifier_llm.api_key == "sk-verifier"
    assert c3.verifier_llm.base_url == "https://api.openai.com/v1"
    assert c3.verifier_llm.model == "gpt-5"
    assert c3.planner_llm is None

    # [planner.llm] inherits omitted fields from [llm] and can override api_key/base_url/model
    o4 = tmp_path / "orch4.toml"
    o4.write_text(
        '[llm]\n'
        'api_key = "sk-main"\n'
        'base_url = "https://openrouter.ai/api/v1"\n'
        'model = "main-model"\n'
        'timeout = 180\n\n'
        '[planner.llm]\n'
        'api_key = "sk-planner"\n'
        'base_url = "https://api.anthropic.com/v1"\n'
        'model = "claude-opus-4"\n'
        'temperature = 0.6\n'
        'reasoning_effort = "high"\n'
        'timeout = 480\n'
    )
    c4 = load_orchestrator_config(o4)
    assert c4.planner_llm is not None
    assert c4.planner_llm.api_key == "sk-planner"
    assert c4.planner_llm.base_url == "https://api.anthropic.com/v1"
    assert c4.planner_llm.model == "claude-opus-4"
    assert c4.planner_llm.temperature == 0.6
    assert c4.planner_llm.reasoning_effort == "high"
    assert c4.planner_llm.timeout == 480


def test_orchestrator_llm_by_difficulty_config_and_roundtrip(tmp_path):
    from erebor.config import (
        deserialize_llm_by_difficulty,
        load_orchestrator_config,
        serialize_llm_by_difficulty,
    )

    p = tmp_path / "orchestrator.toml"
    p.write_text(
        '[llm]\n'
        'api_key = "sk-orch"\n'
        'base_url = "https://openrouter.ai/api/v1"\n'
        'model = "orch-default"\n'
        'timeout = 180\n\n'
        '[llm.easy]\n'
        'model = "qwen/qwen3.7-flash"\n'
        'temperature = 0.3\n\n'
        '[llm.medium]\n'
        'model = "tencent/hy4-flash"\n\n'
        '[llm.hard]\n'
        'model = "z-ai/glm-5.3-flash"\n'
        'reasoning_effort = "high"\n'
        'timeout = 420\n'
    )
    cfg = load_orchestrator_config(p)
    assert set(cfg.llm_by_difficulty.keys()) == {"easy", "medium", "hard"}
    assert cfg.llm_by_difficulty["easy"].model == "qwen/qwen3.7-flash"
    assert cfg.llm_by_difficulty["easy"].api_key == "sk-orch"
    assert cfg.llm_by_difficulty["easy"].temperature == 0.3
    assert cfg.llm_by_difficulty["medium"].model == "tencent/hy4-flash"
    assert cfg.llm_by_difficulty["hard"].model == "z-ai/glm-5.3-flash"
    assert cfg.llm_by_difficulty["hard"].reasoning_effort == "high"
    assert cfg.llm_by_difficulty["hard"].timeout == 420

    raw = serialize_llm_by_difficulty(cfg.llm_by_difficulty)
    restored = deserialize_llm_by_difficulty(raw)
    assert restored["easy"].model == "qwen/qwen3.7-flash"
    assert restored["hard"].timeout == 420


def test_load_erebor_config_kg_llm_override_inherits_base(tmp_path):
    p = tmp_path / "erebor.toml"
    p.write_text(
        '[llm]\n'
        'api_key = "sk-daemon"\n'
        'base_url = "https://openrouter.ai/api/v1"\n'
        'model = "base-daemon-model"\n'
        'timeout = 90\n\n'
        '[llm.kg]\n'
        'model = "kg-specialist-model"\n'
        'temperature = 0.0\n'
        'max_output_tokens = 16384\n'
        'reasoning_effort = "low"\n'
    )
    cfg = load_erebor_config(p)
    assert cfg.llm.model == "base-daemon-model"
    assert cfg.kg_llm is not None
    assert cfg.kg_llm.model == "kg-specialist-model"
    assert cfg.kg_llm.api_key == "sk-daemon"
    assert cfg.kg_llm.base_url == "https://openrouter.ai/api/v1"
    assert cfg.kg_llm.timeout == 90.0
    assert cfg.kg_llm.temperature == 0.0
    assert cfg.kg_llm.max_output_tokens == 16384
    assert cfg.kg_llm.reasoning_effort == "low"

    # Omitting [llm.kg] leaves cfg.kg_llm as None
    p2 = tmp_path / "erebor_plain.toml"
    p2.write_text('[llm]\napi_key = "sk-daemon"\nmodel = "base-daemon-model"\n')
    assert load_erebor_config(p2).kg_llm is None







