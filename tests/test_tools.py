from __future__ import annotations

from erebor.config import ToolConfig, ToolParam, parse_tools
from erebor.tools import BUILTIN_TOOLS, config_schema, run_tool, ToolContext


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


def test_read_parent_artefact_exact_file_and_rejects_escape(tmp_path):
    cur = tmp_path / "task-10"
    parent = tmp_path / "task-7"
    cur.mkdir()
    parent.mkdir()
    (parent / "benchmarks.py").write_text("VALUE = 42\n")

    ctx = ToolContext(workdir=str(cur), parent_workdirs={"7": str(parent)})
    rc = ToolConfig(name="read")

    ok = run_tool(rc, ctx, {"path": "/work/parents/task-7/benchmarks.py"})
    assert "VALUE = 42" in ok

    # Unmounted parent ID rejected
    bad_id = run_tool(rc, ctx, {"path": "/work/parents/task-99/benchmarks.py"})
    assert "ERROR:" in bad_id

    # Directory listing under /work/parents/task-7 rejected (exact file path required)
    bad_dir = run_tool(rc, ctx, {"path": "/work/parents/task-7/."})
    assert "ERROR:" in bad_dir

    # Path traversal rejected
    bad_esc = run_tool(rc, ctx, {"path": "/work/parents/task-7/../../etc/passwd"})
    assert "ERROR:" in bad_esc

    # Write into parent mount rejected
    wc = ToolConfig(name="write")
    bad_write = run_tool(wc, ctx, {"path": "/work/parents/task-7/hack.py", "content": "x"})
    assert "ERROR:" in bad_write


def test_fetch_arxiv_html_and_pdf_fallback(monkeypatch):
    from erebor.tools import arxiv

    # 1. ar5iv HTML path with query excerpting
    html_body = (
        "<html><body><h1>Conformal Prediction Beyond Exchangeability</h1>"
        + ("<p>Background intro text. " * 40)
        + "</p><p>Theorem 1: The coverage gap is bounded by the sum of total variation distances.</p></body></html>"
    )
    monkeypatch.setattr(arxiv, "http_get", lambda url, timeout=30, user_agent=None: (200, html_body, "text/html"))
    out = run_tool(ToolConfig(name="fetch_arxiv"), ToolContext(), {"arxiv_id": "2202.13415", "query": "Theorem 1"})
    assert "source=ar5iv-html" in out
    assert "total variation distances" in out

    # 2. PDF fallback when ar5iv returns 404
    monkeypatch.setattr(arxiv, "http_get", lambda url, timeout=30, user_agent=None: (404, "", "text/html"))
    monkeypatch.setattr(arxiv, "_download_bytes", lambda url, timeout=45, max_bytes=12_000_000: (200, b"%PDF-1.4 fake"))
    monkeypatch.setattr(
        arxiv,
        "_parse_pdf_bytes",
        lambda data: "Algorithm 1: Adaptive Conformal Inference\nalpha_{t+1} = alpha_t + gamma * (alpha - err_t).",
    )
    out2 = run_tool(ToolConfig(name="fetch_arxiv"), ToolContext(), {"arxiv_id": "arXiv:2106.00170", "query": "Algorithm 1"})
    assert "source=arxiv-pdf" in out2
    assert "alpha_{t+1} = alpha_t + gamma" in out2


def test_spec_for_wires_registry_and_config():
    from erebor.agents import spec_for
    from erebor.config import AgentType

    at = AgentType(
        id="research", name="Research", description="", system_prompt="",
        tools=["arxiv_search", "doi_lookup", "read", "ignored_unknown"],
    )
    tools = parse_tools({"doi_lookup": {"type": "http", "url": "https://e"}})
    schemas = spec_for(at, tools)
    names = [s["function"]["name"] for s in schemas]
    assert names == ["search_context", "query_graph", "arxiv_search", "doi_lookup", "read"]


def test_web_search_bing_challenge_regex(monkeypatch):
    from erebor.tools import web_search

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
    from erebor.tools import http as http_mod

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
    from erebor.tools._http import clamp_int

    assert clamp_int(None, 5, 1, 10) == 5
    assert clamp_int("invalid", 5, 1, 10) == 5
    assert clamp_int(100, 5, 1, 10) == 10
    assert clamp_int(-3, 5, 1, 10) == 1
    assert clamp_int("7", 5, 1, 10) == 7


def test_podman_runner_mounts_workdir_and_enforces_default_sandbox_flags(tmp_path, monkeypatch):
    import subprocess
    from erebor.config import PodmanConfig
    from erebor.podman_runner import PodmanRunner

    captured: dict = {}

    def fake_run(cmd, **kwargs):
        captured["cmd"] = list(cmd)
        return subprocess.CompletedProcess(cmd, 0, "ok\n", "")

    monkeypatch.setattr(subprocess, "run", fake_run)
    runner = PodmanRunner(PodmanConfig(run_flags=["--memory=1g"]))
    res = runner.run_script("print('hi')", agent_type="code", workdir=str(tmp_path))

    assert res.exit_code == 0
    cmd = captured["cmd"]
    assert f"{tmp_path.resolve()}:/work:z" in cmd
    assert "-w" in cmd and cmd[cmd.index("-w") + 1] == "/work"
    assert "--network=none" in cmd
    assert "--cpus=1" in cmd
    # Explicit --memory=1g override is preserved without duplicating --memory=512m
    assert "--memory=1g" in cmd
    assert "--memory=512m" not in cmd

    # Parent workdirs are mounted read-only at /work/parents/task-<pid>
    parent_dir = tmp_path / "parent-7"
    parent_dir.mkdir()
    runner.run_script("print('hi')", agent_type="code", workdir=str(tmp_path), parent_workdirs={"7": str(parent_dir)})
    assert f"{parent_dir.resolve()}:/work/parents/task-7:ro,z" in captured["cmd"]


def test_execute_head_tail_preserves_end_summary():
    from erebor.tools.execute import _head_tail

    head = "HEADER_START\n" + ("x" * 2000)
    tail = "\nFINAL_SWEEP_SUMMARY: cov=0.95 miw=1.23"
    out = _head_tail(head + tail, 500)
    assert "HEADER_START" in out
    assert "FINAL_SWEEP_SUMMARY: cov=0.95 miw=1.23" in out
    assert "showing head and tail" in out


def test_podman_image_failure_detection():
    from erebor.podman_runner import is_image_failure, is_podman_failure

    image_errors = [
        (125, 'Error: short-name "erebor-sandbox:latest" did not resolve to an alias'),
        (125, "Error: initializing source docker://bad/img:latest: pinging container registry"),
        (125, "Error: unable to copy from source docker://x/y: manifest unknown"),
        (1, "Error: custom-img:latest: image not known"),
        (1, "Error: no such image: foo:bar"),
        (125, "Trying to pull docker.io/library/nope:latest...\nError: pull access denied"),
        (125, "Error: invalid reference format"),
        (125, "Error: repository does not exist"),
        (127, 'Error: crun: executable file `python` not found in $PATH'),
        (127, ""),
    ]
    for code, stderr in image_errors:
        assert is_image_failure(code, stderr), f"expected image failure for ({code}, {stderr!r})"
        assert is_podman_failure(code, stderr), f"expected podman failure for ({code}, {stderr!r})"

    # Exit 0 is never a failure
    assert not is_image_failure(0, "Error: manifest unknown")
    assert not is_podman_failure(0, "Error: crun: something")

    # Normal Python script traceback is NOT an image or podman infrastructure failure
    py_tb = "Traceback (most recent call last):\n  File '/tmp/script.py', line 1\nZeroDivisionError: division by zero\n"
    assert not is_image_failure(1, py_tb)
    assert not is_podman_failure(1, py_tb)


def test_podman_runner_raises_on_image_and_podman_failures(tmp_path, monkeypatch):
    import subprocess
    import pytest
    from erebor.config import PodmanConfig, ToolConfig
    from erebor.podman_runner import PodmanError, PodmanImageError, PodmanRunner
    from erebor.tools import ToolContext, run_tool

    runner = PodmanRunner(PodmanConfig(images={"default": "missing-img:latest"}))

    # 1. Image failure raises PodmanImageError and escapes run_tool
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda cmd, **kw: subprocess.CompletedProcess(
            cmd, 125, "", 'Error: short-name "missing-img:latest" did not resolve to an alias'
        ),
    )
    with pytest.raises(PodmanImageError) as exc_info:
        runner.run_script("print(1)", workdir=str(tmp_path))
    assert exc_info.value.exit_code == 125
    assert exc_info.value.is_image_error is True

    with pytest.raises(PodmanImageError):
        run_tool(
            ToolConfig(name="execute"),
            ToolContext(runner=runner, workdir=str(tmp_path)),
            {"code": "print(1)"},
        )

    # 2. Podman runtime error (non-image exit 125 / crun error) raises PodmanError
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 125, "", "Error: crun: permission denied"),
    )
    with pytest.raises(PodmanError) as exc_info2:
        runner.run_script("print(1)", workdir=str(tmp_path))
    assert not isinstance(exc_info2.value, PodmanImageError)

    # 3. Missing podman binary raises PodmanError
    def _no_podman(cmd, **kw):
        raise FileNotFoundError("podman")

    monkeypatch.setattr(subprocess, "run", _no_podman)
    with pytest.raises(PodmanError) as exc_info3:
        runner.run_script("print(1)", workdir=str(tmp_path))
    assert exc_info3.value.exit_code == -2

    # 4. Script-level non-zero exit returns RunResult with failed=True so agent can debug in-loop
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda cmd, **kw: subprocess.CompletedProcess(
            cmd, 1, "", "Traceback (most recent call last):\nNameError: name 'x' is not defined\n"
        ),
    )
    res = runner.run_script("print(x)", workdir=str(tmp_path))
    assert res.exit_code == 1
    assert res.failed is True
    assert res.ok is False


def test_podman_available_and_check_image_treat_nonzero_as_failure(monkeypatch):
    import subprocess
    import pytest
    from erebor.config import PodmanConfig
    from erebor.podman_runner import PodmanImageError, PodmanRunner

    runner = PodmanRunner(PodmanConfig(images={"default": "erebor-sandbox:latest"}))

    monkeypatch.setattr(
        subprocess,
        "run",
        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 125, "", "Cannot connect to Podman"),
    )
    assert runner.available() is False
    with pytest.raises(PodmanImageError):
        runner.check_image()

    monkeypatch.setattr(
        subprocess,
        "run",
        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, "", ""),
    )
    assert runner.available() is True
    runner.check_image()

    # Whitespace around configured image names is stripped
    from erebor.config import parse_podman

    pcfg = parse_podman({"images": {"code": " localhost/erebor-sandbox:latest "}})
    assert pcfg.images["code"] == "localhost/erebor-sandbox:latest"
    assert PodmanRunner(PodmanConfig(images={"code": " localhost/erebor-sandbox:latest "}))._image_for("code") == "localhost/erebor-sandbox:latest"


def test_podman_runner_force_removes_container_on_timeout(tmp_path, monkeypatch):
    import subprocess
    from erebor.config import PodmanConfig
    from erebor.podman_runner import PodmanRunner

    seen_cmds: list[list[str]] = []

    def _fake_run(cmd, **kw):
        seen_cmds.append(list(cmd))
        if cmd[:2] == ["podman", "run"]:
            raise subprocess.TimeoutExpired(cmd=cmd, timeout=kw.get("timeout", 30))
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(subprocess, "run", _fake_run)
    runner = PodmanRunner(PodmanConfig(timeout=30, images={"default": "localhost/erebor-sandbox:latest"}))
    res = runner.run_script("while True: pass", workdir=str(tmp_path))

    assert res.exit_code == -1
    assert "timed out after 30s" in res.stderr
    assert len(seen_cmds) == 2
    run_cmd, rm_cmd = seen_cmds
    assert "--name" in run_cmd
    cname = run_cmd[run_cmd.index("--name") + 1]
    assert cname.startswith("erebor-")
    assert "--timeout=40" in run_cmd
    assert rm_cmd == ["podman", "rm", "-f", cname]





