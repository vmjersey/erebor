from __future__ import annotations

from swarm.config import ToolConfig, ToolParam, parse_tools
from swarm.tools import BUILTIN_TOOLS, config_schema, run_tool, ToolContext


def test_parse_tools_http_and_builtin():
    raw = {
        "arxiv_search": {"type": "builtin"},
        "doi_lookup": {
            "type": "http",
            "method": "get",
            "url": "https://api.crossref.org/works",
            "params": [
                {"name": "query", "required": True},
                {"name": "rows", "default": 5},
            ],
            "headers": {"accept": "application/json"},
        },
    }
    tools = parse_tools(raw)
    assert tools["arxiv_search"].type == "builtin"
    doi = tools["doi_lookup"]
    assert doi.type == "http"
    assert doi.method == "GET"
    assert doi.url == "https://api.crossref.org/works"
    assert [p.name for p in doi.params] == ["query", "rows"]
    assert doi.params[0].required is True
    assert doi.params[1].default == 5
    assert doi.headers == {"accept": "application/json"}


def test_config_schema_built():
    tc = ToolConfig(name="doi_lookup", type="http", params=[ToolParam(name="q", required=True)])
    schema = config_schema(tc)
    assert schema["function"]["name"] == "doi_lookup"
    assert "q" in schema["function"]["parameters"]["properties"]
    assert schema["function"]["parameters"]["required"] == ["q"]


def test_builtin_registry_has_research_tools():
    assert {"arxiv_search", "web_search", "execute", "read", "write"} <= set(BUILTIN_TOOLS)


def test_run_tool_unknown_name():
    ctx = ToolContext()
    tc = ToolConfig(name="does_not_exist")
    out = run_tool(tc, ctx, {})
    assert "not a known builtin" in out


def test_run_tool_http_requires_missing_param():
    ctx = ToolContext()
    tc = ToolConfig(name="x", type="http", url="https://e", params=[ToolParam(name="q", required=True)])
    out = run_tool(tc, ctx, {})
    assert "missing required parameter 'q'" in out


def test_run_write_then_read_scoped_to_workdir(tmp_path):
    ctx = ToolContext(workdir=str(tmp_path))
    tc = ToolConfig(name="write")
    out = run_tool(tc, ctx, {"path": "notes.md", "content": "hello world"})
    assert "wrote 11 chars" in out
    assert (tmp_path / "notes.md").read_text() == "hello world"

    rc = ToolConfig(name="read")
    out2 = run_tool(rc, ctx, {"path": "notes.md"})
    assert "hello world" in out2


def test_read_rejects_path_escape(tmp_path):
    ctx = ToolContext(workdir=str(tmp_path))
    tc = ToolConfig(name="read")
    out = run_tool(tc, ctx, {"path": "../../etc/passwd"})
    assert "outside task workdir" in out


def test_spec_for_wires_registry_and_config():
    from swarm.agents import spec_for
    from swarm.config import AgentType

    at = AgentType(
        id="research", name="Research", description="", system_prompt="",
        tools=["arxiv_search", "doi_lookup", "read", "ignored_unknown"],
    )
    tools = parse_tools({"doi_lookup": {"type": "http", "url": "https://e"}})
    schemas = spec_for(at, tools)
    names = [s["function"]["name"] for s in schemas]
    assert names == ["search_context", "arxiv_search", "doi_lookup", "read"]