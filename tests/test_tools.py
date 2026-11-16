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


def test_web_search_bing_challenge_regex(monkeypatch):
    from swarm.tools import web_search

    monkeypatch.setattr(web_search, "_try_ddg", lambda q, limit: None)
    monkeypatch.setattr(
        web_search,
        "http_get",
        lambda url, user_agent=None: (200, "<html>Please verify you are a human (captcha)</html>", "text/html"),
    )
    out = web_search.run_web_search(ToolContext(), {"query": "test query"})
    assert "challenge page" in out

    monkeypatch.setattr(
        web_search,
        "http_get",
        lambda url, user_agent=None: (200, "<html>nothing matching</html>", "text/html"),
    )
    out2 = web_search.run_web_search(ToolContext(), {"query": "test query"})
    assert "No web results" in out2


def test_run_http_supports_path_header_and_query_params(monkeypatch):
    from swarm.tools import http as http_mod

    captured = {}

    def fake_http_get(url, timeout=30, user_agent=None, headers=None):
        captured["url"] = url
        captured["headers"] = headers
        return 200, '{"ok": true}', "application/json"

    monkeypatch.setattr(http_mod, "http_get", fake_http_get)
    tc = ToolConfig(
        name="repo_lookup",
        type="http",
        url="https://api.example.com/items/{item_id}",
        headers={"Accept": "application/json"},
        params=[
            ToolParam(name="item_id", kind="path", required=True),
            ToolParam(name="q", kind="query", required=True),
            ToolParam(name="X-Token", kind="header", default="secret"),
        ],
    )
    out = run_tool(tc, ToolContext(), {"item_id": "a/b", "q": "hello world"})
    assert '"ok": true' in out
    assert captured["url"] == "https://api.example.com/items/a%2Fb?q=hello%20world"
    assert captured["headers"] == {"Accept": "application/json", "X-Token": "secret"}


def test_clamp_int():
    from swarm.tools._http import clamp_int

    assert clamp_int(None, 5, 1, 10) == 5
    assert clamp_int("invalid", 5, 1, 10) == 5
    assert clamp_int(100, 5, 1, 10) == 10
    assert clamp_int(-3, 5, 1, 10) == 1
    assert clamp_int("7", 5, 1, 10) == 7

