from __future__ import annotations

import pytest

from swarm.config import load_agent_config, load_problem, load_swarm_config

SWARM_TOML = """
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


def test_load_swarm_config(tmp_path):
    p = tmp_path / "swarm.toml"
    p.write_text(SWARM_TOML)
    cfg = load_swarm_config(p)
    assert cfg.llm.model == "gpt-test"
    assert cfg.llm.api_key == "sk-test"
    assert cfg.embeddings.model_name == "embed-test"
    assert cfg.budget.max_tokens == 100000
    assert cfg.budget.max_money == 0.5
    assert cfg.orchestrator_agent_max == 5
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


def test_load_problem(tmp_path):
    p = tmp_path / "problem.toml"
    p.write_text('question = "Is GNN the right tool for tabular data?"\n')
    prob = load_problem(p)
    assert prob.question == "Is GNN the right tool for tabular data?"


def test_load_problem_empty(tmp_path):
    p = tmp_path / "problem.toml"
    p.write_text("[unused]\n")
    prob = load_problem(p)
    assert prob.question == ""