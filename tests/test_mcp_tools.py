from __future__ import annotations

import asyncio
import socket
import threading
import time

import pytest

from erebor.agent_loop import AgentHarness
from erebor.config import AgentType, load_agent_config, parse_tools
from erebor.tools.mcp_client import make_mcp_tool_name


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_parse_mcp_tools_http_stdio_and_validation(tmp_path):
    ca = tmp_path / "ca.pem"
    ca.write_text("dummy", encoding="utf-8")

    agent_toml = tmp_path / "agent.toml"
    agent_toml.write_text(
        """
daemon_endpoint = "http://127.0.0.1:8000/mcp"

[tools.docs]
type = "mcp"
url = "https://mcp.example.internal/mcp"
description = "Internal corpus search"
headers = { Authorization = "Bearer tok" }
ca_file = "ca.pem"
timeout = 15
allowed_types = ["Research", "code"]
include_tools = ["search_docs"]

[tools.local_math]
type = "mcp"
command = "python"
args = ["-m", "math_mcp"]
env = { MODE = "fast" }
exclude_tools = ["dangerous"]
""".strip(),
        encoding="utf-8",
    )

    cfg = load_agent_config(agent_toml)
    assert set(cfg.tools) == {"docs", "local_math"}

    docs = cfg.tools["docs"]
    assert docs.type == "mcp"
    assert docs.transport == "http"
    assert docs.url == "https://mcp.example.internal/mcp"
    assert docs.headers == {"Authorization": "Bearer tok"}
    assert docs.ca_file == str(ca.resolve())
    assert docs.allowed_types == ["research", "code"]
    assert docs.include_tools == ["search_docs"]

    local = cfg.tools["local_math"]
    assert local.type == "mcp"
    assert local.transport == "stdio"
    assert local.command == "python"
    assert local.args == ["-m", "math_mcp"]
    assert local.env == {"MODE": "fast"}
    assert local.exclude_tools == ["dangerous"]

    with pytest.raises(ValueError, match="requires a non-empty 'url'"):
        parse_tools({"bad_http": {"type": "mcp", "transport": "http"}})
    with pytest.raises(ValueError, match="requires a non-empty 'command'"):
        parse_tools({"bad_stdio": {"type": "mcp", "transport": "stdio"}})
    with pytest.raises(ValueError, match="unsupported MCP transport"):
        parse_tools({"bad_tr": {"type": "mcp", "transport": "websocket", "url": "ws://x"}})


def test_mcp_tool_discovery_prompt_guide_role_gating_and_roundtrip_call(tmp_path):
    from mcp.server.mcpserver import MCPServer
    import uvicorn

    port = _free_port()
    mcp = MCPServer("test-external-mcp")

    @mcp.tool(name="add_numbers", description="Add two integers and return their sum.")
    def add_numbers(a: int, b: int) -> str:
        return str(a + b)

    @mcp.tool(name="secret_tool", description="Should be excluded by exclude_tools.")
    def secret_tool() -> str:
        return "secret"

    app = mcp.streamable_http_app(streamable_http_path="/mcp")
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    deadline = time.time() + 10.0
    while time.time() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                break
        except OSError:
            time.sleep(0.05)

    try:
        agent_toml = tmp_path / "agent.toml"
        agent_toml.write_text(
            f"""
daemon_endpoint = "http://127.0.0.1:8000/mcp"

[tools.math_srv]
type = "mcp"
transport = "http"
url = "http://127.0.0.1:{port}/mcp"
description = "Exact arithmetic helper"
exclude_tools = ["secret_tool"]
""".strip(),
            encoding="utf-8",
        )
        acfg = load_agent_config(agent_toml)
        # Gate by referencing "math_srv" in `code`'s tools list (just like HTTP tools)
        acfg.agent_types = [
            AgentType(id="code", name="Code", description="", system_prompt="Code role", tools=["read", "math_srv"]),
            AgentType(id="research", name="Research", description="", system_prompt="Research role", tools=["read"]),
        ]
        harness = AgentHarness(acfg, name="worker-1", workdir=str(tmp_path))

        counts = asyncio.run(harness._mcp_tools.discover_all())
        assert counts == {"math_srv": 1}

        qname = make_mcp_tool_name("math_srv", "add_numbers")
        assert harness._mcp_tools.has_tool(qname)
        assert not harness._mcp_tools.has_tool(make_mcp_tool_name("math_srv", "secret_tool"))

        # Allowed role ('code', which listed "math_srv") sees the discovered tool schema + prompt guide (and no dummy "math_srv" schema)
        msgs_code, tools_code = harness._build_initial_messages(
            {"title": "Compute", "description": "Add 19 + 23", "required_agent_type": "code"},
            context=[],
        )
        tool_names_code = [t["function"]["name"] for t in tools_code]
        assert qname in tool_names_code
        assert "math_srv" not in tool_names_code
        assert "AVAILABLE EXTERNAL MCP TOOLS" in msgs_code[0]["content"]
        assert "Exact arithmetic helper" in msgs_code[0]["content"]
        assert qname in msgs_code[0]["content"]
        assert "a*, b*" in msgs_code[0]["content"]

        # Disallowed role ('research') does NOT see the tool or prompt guide
        msgs_res, tools_res = harness._build_initial_messages(
            {"title": "Survey", "description": "Read papers", "required_agent_type": "research"},
            context=[],
        )
        assert qname not in [t["function"]["name"] for t in tools_res]
        assert "AVAILABLE EXTERNAL MCP TOOLS" not in msgs_res[0]["content"]

        # Live round-trip invocation through AgentHarness._run_llm_tool
        out = asyncio.run(
            harness._run_llm_tool(
                None,  # type: ignore[arg-type]
                1,
                {"title": "Compute", "description": "Add", "required_agent_type": "code"},
                qname,
                {"a": 19, "b": 23},
            )
        )
        assert out == "42"

        # Verify orchestrator.toml [tools.*] -> daemon store -> worker _merge_daemon_tools auto-discovery
        from erebor.config import load_orchestrator_config, serialize_tools
        from erebor.store.db import TaskStore

        orch_toml = tmp_path / "orchestrator.toml"
        orch_toml.write_text(
            f"""
daemon_endpoint = "http://127.0.0.1:8000/mcp"

[tools.math_srv]
type = "mcp"
transport = "http"
url = "http://127.0.0.1:{port}/mcp"
description = "Synced from orchestrator"
exclude_tools = ["secret_tool"]

[tools.crossref]
type = "http"
url = "https://api.crossref.org/works"
params = [{{ name = "query", in = "query", required = true }}]

[[agent_types]]
id = "code"
name = "Code"
description = "Coding"
system_prompt = "Code role"
tools = ["read", "math_srv", "crossref"]
""".strip(),
            encoding="utf-8",
        )
        ocfg = load_orchestrator_config(orch_toml)
        assert set(ocfg.tools) == {"math_srv", "crossref"}

        store = TaskStore(tmp_path / "sync.db")
        store.set_tool_configs(serialize_tools(ocfg.tools))
        persisted = store.get_tool_configs()
        assert "math_srv" in persisted and "crossref" in persisted

        # Bare worker with NO [tools.*] in agent.toml inherits both tools and auto-discovers MCP tools!
        bare_agent_toml = tmp_path / "bare_agent.toml"
        bare_agent_toml.write_text('daemon_endpoint = "http://127.0.0.1:8000/mcp"\n', encoding="utf-8")
        bare_harness = AgentHarness(load_agent_config(bare_agent_toml), name="bare-w", workdir=str(tmp_path))
        bare_harness._merge_daemon_agent_types(
            [{"id": "code", "name": "Code", "description": "Coding", "system_prompt": "Code role", "tools": ["read", "math_srv", "crossref"]}]
        )
        asyncio.run(bare_harness._merge_daemon_tools(persisted))
        assert bare_harness._mcp_tools.has_tool(qname)
        assert "crossref" in bare_harness.cfg.tools
        out2 = asyncio.run(
            bare_harness._run_llm_tool(
                None,  # type: ignore[arg-type]
                2,
                {"title": "Compute", "description": "Add", "required_agent_type": "code"},
                qname,
                {"a": 100, "b": 23},
            )
        )
        assert out2 == "123"
    finally:
        server.should_exit = True
        thread.join(timeout=3.0)
