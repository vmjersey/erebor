from __future__ import annotations

import asyncio
import json

from erebor.agent_loop import AgentHarness
from erebor.config import AgentConfig, LLMConfig
from erebor.llm import LLMConnectionError


class _FakeClient:
    """Minimal async MCP client stub returning JSON strings, like the real tool()."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict]] = []

    async def tool(self, name: str, **kwargs: object) -> str:
        self.calls.append((name, kwargs))
        if name == "claim_task":
            return json.dumps(
                {
                    "claimed": True,
                    "task": {"id": 1, "title": "T", "description": "d", "required_agent_type": ""},
                    "workdir": "/tmp/w",
                    "lease_ttl": 240000.0,
                }
            )
        if name in ("search_context", "submit_result"):
            return "[]" if name == "search_context" else json.dumps({"ok": True})
        return "{}"


def _bool(name: str, calls: list["tuple[str, dict]"]) -> bool:
    return any(c[0] == name for c in calls)


async def _run_once(bomb: type[BaseException]) -> list["tuple[str, dict]"]:
    cfg = AgentConfig(llm=LLMConfig(api_key="x", base_url="http://llm.test/v1"))
    harness = AgentHarness(cfg, name="test", workdir="/tmp/opencode")

    async def _boom(self, c, task, tid, context, resume=""):
        if bomb is LLMConnectionError:
            raise LLMConnectionError("http://llm.test/v1", "APIConnectionError: no reply")
        raise bomb("boom")

    harness._work = _boom  # type: ignore[method-assign]
    client = _FakeClient()
    try:
        await harness._run_once(client)
    finally:
        harness.shutdown()
    return client.calls


def test_llm_connection_error_releases_not_fails():
    calls = asyncio.run(_run_once(LLMConnectionError))
    # task is returned to the queue for retry, NOT marked failed and NOT submitted
    assert _bool("release_task", calls)
    assert not _bool("mark_failed", calls)
    assert not _bool("submit_result", calls)


def test_generic_task_error_still_marks_failed():
    calls = asyncio.run(_run_once(RuntimeError))
    assert _bool("mark_failed", calls)
    assert not _bool("release_task", calls)
    assert not _bool("submit_result", calls)
def test_work_uses_per_type_system_prompt():
    from erebor.config import AgentType
    from erebor.prompts import AGENT_SYSTEM

    cfg = AgentConfig(llm=LLMConfig(api_key="x", base_url="http://llm.test/v1"))
    cfg.agent_types = [AgentType(id="research", name="Research", description="d",
                                 system_prompt="TYPE_SPECIFIC: be thorough and cite sources.")]
    harness = AgentHarness(cfg, name="test", workdir="/tmp/opencode")

    from erebor.llm import ChatResult

    captured = {}

    def fake_chat_tools(messages, tools, **kw):
        captured["system"] = messages[0]["content"]
        return ChatResult(content="stub result", tool_calls=[])

    harness.llm.chat_tools = fake_chat_tools  # type: ignore[assignment]
    harness.llm.chat = lambda *a, **k: "YES"  # completion gate + final result

    class FakeCL:
        async def tool(self, *a, **k):
            return "{}"

    async def _go():
        await harness._work(FakeCL(), {"id": 1, "title": "T", "description": "work",
                                      "required_agent_type": "research"}, 1, [])

    asyncio.run(_go())
    harness.shutdown()
    assert "TYPE_SPECIFIC: be thorough" in captured["system"]
    assert AGENT_SYSTEM.splitlines()[0] in captured["system"]  # universal rules still present


def test_agent_identity_not_corrupted_by_persist_agent_id(tmp_path):
    cfg = AgentConfig()
    h1 = AgentHarness(cfg, name="test", workdir=str(tmp_path))
    uid1 = h1.agent_uid
    h1._persist_agent_id(42)
    h1.shutdown()

    # Restarting in the same workdir must load the clean UUID without the agent_id=... line
    h2 = AgentHarness(cfg, name="test", workdir=str(tmp_path))
    try:
        assert h2.agent_uid == uid1
        assert "agent_id=" not in h2.agent_uid
        assert "\n" not in h2.agent_uid
    finally:
        h2.shutdown()


def test_work_appends_assistant_result_and_preserves_long_draft():
    from erebor.config import AgentType
    from erebor.llm import ChatResult

    cfg = AgentConfig(llm=LLMConfig(api_key="x", base_url="http://llm.test/v1"))
    cfg.agent_types = [AgentType(id="research", name="Research", description="d", system_prompt="")]
    harness = AgentHarness(cfg, name="test", workdir="/tmp/opencode")

    long_draft = "Detailed research findings with citations and full analysis. " * 6  # > 200 chars
    seen_completion_messages: list[dict] = []

    def fake_chat_tools(messages, tools, **kw):
        return ChatResult(content=long_draft, tool_calls=[])

    def fake_chat(messages, **kw):
        tail = messages[-1]["content"]
        if tail.startswith("Is the task complete?"):
            seen_completion_messages.extend(messages)
            return "YES"
        return "See above."  # short meta-reply that must not clobber long_draft

    harness.llm.chat_tools = fake_chat_tools  # type: ignore[assignment]
    harness.llm.chat = fake_chat  # type: ignore[assignment]

    class FakeCL:
        async def tool(self, *a, **k):
            return "{}"

    async def _go():
        return await harness._work(
            FakeCL(),
            {"id": 1, "title": "T", "description": "work", "required_agent_type": "research"},
            1,
            [],
        )

    out = asyncio.run(_go())
    harness.shutdown()
    # The assistant's draft was present in `messages` when the completion check was asked
    assert any(m.get("role") == "assistant" and m.get("content") == long_draft for m in seen_completion_messages)
    # The full draft was preserved instead of being overwritten by the short "See above." reply
    assert out == long_draft


def test_work_final_turn_disables_reasoning_fallback():
    from types import SimpleNamespace
    from erebor.config import AgentType
    from erebor.llm import ChatResult

    cfg = AgentConfig(llm=LLMConfig(api_key="x", base_url="http://llm.test/v1"))
    cfg.agent_types = [AgentType(id="research", name="Research", description="d", system_prompt="")]
    harness = AgentHarness(cfg, name="test", workdir="/tmp/opencode")

    draft = "Concrete cited result from tool loop."

    def fake_chat_tools(messages, tools, **kw):
        return ChatResult(content=draft, tool_calls=[])

    def fake_complete(messages, tools=None, temperature=0.2, **_kw):
        tail = messages[-1]["content"]
        if tail.startswith("Is the task complete?"):
            return SimpleNamespace(
                finish_reason="stop",
                message=SimpleNamespace(content="", reasoning_content="YES"),
            )
        # Final synthesis turn: model ran out of tokens while thinking -> empty content, long CoT in reasoning_content
        return SimpleNamespace(
            finish_reason="length",
            message=SimpleNamespace(
                content="",
                reasoning_content="Wait, let me deliberate internally about how to format this..." * 10,
            ),
        )

    harness.llm.chat_tools = fake_chat_tools  # type: ignore[assignment]
    harness.llm._complete = fake_complete  # type: ignore[method-assign]

    class FakeCL:
        async def tool(self, *a, **k):
            return "{}"

    async def _go():
        return await harness._work(
            FakeCL(),
            {"id": 1, "title": "T", "description": "work", "required_agent_type": "research"},
            1,
            [],
        )

    out = asyncio.run(_go())
    harness.shutdown()
    # The completion check still used reasoning_content ("YES"), while the final deliverable
    # did NOT leak the raw internal monologue and instead fell back to the real draft.
    assert out == draft


def test_agent_inherits_daemon_podman_config_with_local_override():
    from erebor.config import PodmanConfig

    cfg = AgentConfig(podman=PodmanConfig(images={"research": "custom-research:1"}))
    h = AgentHarness(cfg, name="test", workdir="/tmp/opencode")
    try:
        h._merge_daemon_podman(
            {
                "images": {"default": "erebor-sandbox:latest", "code": "erebor-sandbox:latest", "research": "ignored"},
                "run_flags": ["--memory=1g"],
            }
        )
        assert h.podman._image_for("code") == "erebor-sandbox:latest"
        assert h.podman._image_for("default") == "erebor-sandbox:latest"
        # Local agent.toml override wins over daemon default
        assert h.podman._image_for("research") == "custom-research:1"
        assert "--memory=1g" in h.podman._effective_flags()
    finally:
        h.shutdown()


def test_work_adapts_reasoning_and_max_tokens_on_finish_length():
    from erebor.config import AgentType
    from erebor.llm import ChatResult

    cfg = AgentConfig(
        llm=LLMConfig(api_key="x", model="qwen/qwen3.8-flash", max_output_tokens=8192, reasoning_effort="medium"),
        agent_types=[AgentType(id="planner", name="Planner", description="d", system_prompt="p", tools=["read"])],
        max_loop_iterations=3,
    )
    h = AgentHarness(cfg, name="t", workdir="/tmp/erebor-test-adapt")

    seen_calls: list[tuple[str, int | None, str | None]] = []

    class FakeLLM:
        last_finish_reason = ""
        last_from_reasoning = False

        def chat_tools(self, messages, tools, *, max_tokens=None, reasoning_effort=None):
            seen_calls.append(("chat_tools", max_tokens, reasoning_effort))
            if len(seen_calls) == 1:
                self.last_finish_reason = "length"
                self.last_from_reasoning = True
                return ChatResult(content="", tool_calls=[])
            self.last_finish_reason = "stop"
            self.last_from_reasoning = False
            return ChatResult(content="Complete theorem and proof." * 12, tool_calls=[])

        def chat(self, messages, *, max_tokens=None, reasoning_effort=None):
            seen_calls.append(("chat", max_tokens, reasoning_effort))
            self.last_finish_reason = "stop"
            self.last_from_reasoning = False
            if "Reply YES or NO" in messages[-1]["content"]:
                return "YES"
            return "Final self-contained deliverable." * 10

    h.llm = FakeLLM()  # type: ignore[assignment]

    class FakeCL:
        async def tool(self, *a, **k):
            return "{}"

    try:
        out = asyncio.run(
            h._work(
                FakeCL(),
                {"id": 7, "title": "T", "description": "prove bound", "required_agent_type": "planner", "difficulty": "hard"},
                7,
                [],
            )
        )
    finally:
        h.shutdown()

    assert "Complete theorem and proof." in out
    # First call used config defaults (None overrides); after finish=length empty output,
    # second call stepped down reasoning_effort to "low" and doubled max_tokens to 16384.
    assert seen_calls[0] == ("chat_tools", None, None)
    assert seen_calls[1] == ("chat_tools", 16384, "low")
    # Redundant finalization call is skipped since turn 2 already produced a complete draft.
    assert len(seen_calls) == 3  # turn 1 (empty), turn 2 (draft), completion gate (YES)


def test_fetch_arxiv_dup_guard_and_per_paper_cap(monkeypatch):
    from erebor.config import AgentType
    import erebor.tools as tools_mod

    calls = []
    monkeypatch.setattr(tools_mod, "run_tool", lambda tc, ctx, args: (calls.append(args), "excerpt text")[1])

    cfg = AgentConfig(
        agent_types=[AgentType(id="research", name="R", description="d", system_prompt="p", tools=["fetch_arxiv"])],
    )
    h = AgentHarness(cfg, name="t", workdir="/tmp/erebor-test-fetch-cap")

    class FakeCL:
        async def tool(self, *a, **k):
            return "{}"

    task = {"id": 1, "title": "T", "description": "d", "required_agent_type": "research"}
    try:
        # 1st fetch succeeds
        r1 = asyncio.run(h._run_llm_tool(FakeCL(), 1, task, "fetch_arxiv", {"arxiv_id": "arXiv:2202.13415v2", "query": "Theorem 1"}))
        assert r1 == "excerpt text"
        # Exact duplicate (normalized arxiv: prefix + v2 suffix) is blocked
        r_dup = asyncio.run(h._run_llm_tool(FakeCL(), 1, task, "fetch_arxiv", {"arxiv_id": "2202.13415", "query": "theorem  1"}))
        assert "ALREADY FETCHED" in r_dup
        # 2nd and 3rd distinct queries on same paper succeed
        r2 = asyncio.run(h._run_llm_tool(FakeCL(), 1, task, "fetch_arxiv", {"arxiv_id": "2202.13415", "query": "Theorem 2"}))
        r3 = asyncio.run(h._run_llm_tool(FakeCL(), 1, task, "fetch_arxiv", {"arxiv_id": "2202.13415", "query": "Theorem 5"}))
        assert r2 == "excerpt text" and r3 == "excerpt text"
        # 4th distinct query on the same paper hits per-paper cap
        r4 = asyncio.run(h._run_llm_tool(FakeCL(), 1, task, "fetch_arxiv", {"arxiv_id": "2202.13415", "query": "Section 4"}))
        assert "FETCH CAP REACHED" in r4
        # A different paper is unaffected
        r_other = asyncio.run(h._run_llm_tool(FakeCL(), 1, task, "fetch_arxiv", {"arxiv_id": "2106.00170", "query": "Theorem 1"}))
        assert r_other == "excerpt text"
        assert len(calls) == 4
    finally:
        h.shutdown()


def test_exec_log_has_failure_detection():
    from erebor.agent_loop import _exec_log_has_failure

    assert _exec_log_has_failure("ALL PASS (<0.02): False") is True
    assert _exec_log_has_failure("signed integral == delta: False") is True
    assert _exec_log_has_failure("Check 3: FAIL") is True
    assert _exec_log_has_failure("AssertionError: sum != 1.0") is True
    assert _exec_log_has_failure("All<=5: ✗") is True
    assert _exec_log_has_failure("ALL PASS (<0.02): True\nsum=1.000000") is False
    assert _exec_log_has_failure("TEST a vs b: p=0.317 significant=False\nconverged=False\nreopened=False") is False
    assert _exec_log_has_failure("ok=False") is True
    assert _exec_log_has_failure("") is False


def test_tool_budget_two_turn_warning_injected():
    from erebor.config import AgentType
    from erebor.llm import ChatResult, ChatToolCall

    cfg = AgentConfig(
        llm=LLMConfig(api_key="x", model="gpt-4o-mini"),
        agent_types=[AgentType(id="planner", name="Planner", description="d", system_prompt="p", tools=["read"])],
        max_loop_iterations=2,
        max_tool_turns=4,
    )
    h = AgentHarness(cfg, name="t", workdir="/tmp/erebor-test-tool-warn")

    saw_warning = []

    class FakeLLM:
        last_finish_reason = "tool_calls"
        last_from_reasoning = False
        turn = 0

        def chat_tools(self, messages, tools, **_kw):
            self.turn += 1
            if any("TOOL BUDGET WARNING" in str(m.get("content", "")) for m in messages):
                saw_warning.append(self.turn)
                self.last_finish_reason = "stop"
                return ChatResult(content="Complete theorem and proof." * 12, tool_calls=[])
            return ChatResult(
                content="",
                tool_calls=[ChatToolCall(id=f"c{self.turn}", name="query_graph", arguments={"query": f"q{self.turn}"})],
            )

        def chat(self, messages, **_kw):
            self.last_finish_reason = "stop"
            self.last_from_reasoning = False
            if "Reply YES or NO" in messages[-1]["content"]:
                return "YES"
            return "Final self-contained deliverable." * 10

    h.llm = FakeLLM()  # type: ignore[assignment]

    class FakeCL:
        async def tool(self, *a, **k):
            return "{}"

    try:
        out = asyncio.run(
            h._work(
                FakeCL(),
                {"id": 9, "title": "T", "description": "prove", "required_agent_type": "planner", "difficulty": "hard"},
                9,
                [],
            )
        )
    finally:
        h.shutdown()

    # With max_tool_turns=4, warning is injected after tool turn 2 (4 - 2), so turn 3 sees it
    assert saw_warning == [3]
    assert "Complete theorem and proof." in out


def test_zero_shared_disk_artefact_staging_and_upload(tmp_path):
    from erebor.llm import Budget
    from erebor.mcp_server import EreborServer
    from erebor.store.db import TaskStore

    daemon_art = tmp_path / "daemon_artefacts"
    worker_dir = tmp_path / "remote_worker"
    store = TaskStore(tmp_path / "d.db")
    srv = EreborServer(store, None, Budget(), artefacts_path=str(daemon_art))

    # Parent task #1 on daemon has a Python module artefact
    p = store.add_task("Parent Mod", "d", "code", 10, "verified", "o")
    store.save_artefact(p.id, "helper.py", "VAL = 42\n", "code", base_dir=str(daemon_art))

    # Child task #2 depends on #1 and has a prior partial file
    ch = store.add_task("Child Task", "d", "code", 10, "queued", "o")
    store.add_dependencies(ch.id, [p.id])
    store.save_artefact(ch.id, "notes.txt", "prior note", "text", base_dir=str(daemon_art))

    tools = srv.server._tool_manager._tools

    class DirectMCPClient:
        async def tool(self, tool_name, **kw):
            return tools[tool_name].fn(**kw)

    h = AgentHarness(AgentConfig(), name="remote-1", workdir=str(worker_dir))
    try:
        async def _go():
            c = DirectMCPClient()
            claimed = json.loads(await c.tool("claim_task", agent_id=h.agent_uid))
            assert claimed["claimed"] is True
            assert claimed["parent_artefacts"][str(p.id)] == ["helper.py"]

            stage_dir, parent_dirs, mtimes = await h._stage_workspace(c, ch.id, claimed)
            # Worker staged files locally inside worker_dir, NOT daemon_art
            assert str(worker_dir) in stage_dir
            assert (Path(stage_dir) / "notes.txt").read_text() == "prior note"
            assert (Path(parent_dirs[str(p.id)]) / "helper.py").read_text() == "VAL = 42\n"

            # Worker writes a new Python file, binary PNG, and a nested subdirectory file
            (Path(stage_dir) / "run.py").write_text("print(42)\n")
            (Path(stage_dir) / "plot.png").write_bytes(b"\x89PNG\r\n\x1a\nFAKE")
            (Path(stage_dir) / "plots").mkdir()
            (Path(stage_dir) / "plots" / "fig1.txt").write_text("nested plot data\n")

            await h._upload_staged_artefacts(c, ch.id, stage_dir, mtimes)

        from pathlib import Path
        asyncio.run(_go())
    finally:
        h.shutdown()

    # Daemon received text, binary, and nested subdirectory artefacts over MCP!
    assert (daemon_art / f"task-{ch.id}" / "run.py").read_text() == "print(42)\n"
    assert (daemon_art / f"task-{ch.id}" / "plot.png").read_bytes() == b"\x89PNG\r\n\x1a\nFAKE"
    assert (daemon_art / f"task-{ch.id}" / "plots" / "fig1.txt").read_text() == "nested plot data\n"


def test_fatal_403_auto_pauses_and_backs_off(tmp_path):
    from erebor.llm import LLMConnectionError

    cfg = AgentConfig()
    h = AgentHarness(cfg, name="w1", workdir=str(tmp_path / "w1"))
    tool_calls: list[tuple[str, dict]] = []

    class FakeClient:
        async def tool(self, name: str, **kw):
            tool_calls.append((name, kw))
            if name == "claim_task":
                return json.dumps({
                    "claimed": True,
                    "task": {"id": 7, "title": "T7", "description": "D7", "difficulty": "medium", "required_agent_type": "research"},
                    "workdir": str(tmp_path / "t7"),
                    "lease_ttl": 60,
                })
            return json.dumps({"ok": True})

    async def _fail_work(*_a, **_kw):
        raise LLMConnectionError(
            "https://openrouter.ai/api/v1",
            "PermissionDeniedError: Error code: 403 - Key limit exceeded",
            status_code=403,
        )

    h._work = _fail_work  # type: ignore[method-assign]
    try:
        handled = asyncio.run(h._run_once(FakeClient()))
        assert handled is False
        assert any(name == "pause_run" for name, _ in tool_calls)
        assert any(name == "release_task" for name, _ in tool_calls)
        assert h._llm_error_streak == 1
        assert h._llm_backoff_until > 0
    finally:
        h.shutdown()


def test_transient_llm_error_backs_off_without_pausing(tmp_path):
    from erebor.llm import LLMConnectionError

    cfg = AgentConfig()
    h = AgentHarness(cfg, name="w2", workdir=str(tmp_path / "w2"))
    tool_calls: list[tuple[str, dict]] = []

    class FakeClient:
        async def tool(self, name: str, **kw):
            tool_calls.append((name, kw))
            if name == "claim_task":
                return json.dumps({
                    "claimed": True,
                    "task": {"id": 8, "title": "T8", "description": "D8", "difficulty": "easy", "required_agent_type": "research"},
                    "workdir": str(tmp_path / "t8"),
                    "lease_ttl": 60,
                })
            return json.dumps({"ok": True})

    async def _fail_work(*_a, **_kw):
        raise LLMConnectionError(
            "https://openrouter.ai/api/v1",
            "APITimeoutError: Request timed out",
            status_code=504,
        )

    h._work = _fail_work  # type: ignore[method-assign]
    try:
        handled = asyncio.run(h._run_once(FakeClient()))
        assert handled is False
        assert not any(name == "pause_run" for name, _ in tool_calls)
        assert any(name == "release_task" for name, _ in tool_calls)
        assert h._llm_error_streak == 1
        assert h._llm_backoff_until > 0
    finally:
        h.shutdown()


def test_duplicate_write_and_read_guard(monkeypatch, tmp_path):
    from erebor.config import AgentType
    import erebor.tools as tools_mod

    calls = []
    monkeypatch.setattr(tools_mod, "run_tool", lambda tc, ctx, args: (calls.append((tc.name, args)), "ok")[1])

    cfg = AgentConfig(
        agent_types=[AgentType(id="code", name="C", description="d", system_prompt="p", tools=["read", "write", "execute"])],
    )
    h = AgentHarness(cfg, name="t", workdir=str(tmp_path / "dup-rw"))

    class FakeCL:
        async def tool(self, *a, **k):
            return "{}"

    task = {"id": 1, "title": "T", "description": "d", "required_agent_type": "code"}
    try:
        # 1st write succeeds; identical 2nd write is blocked
        assert asyncio.run(h._run_llm_tool(FakeCL(), 1, task, "write", {"path": "a.py", "content": "x = 1\n"})) == "ok"
        r_dup_w = asyncio.run(h._run_llm_tool(FakeCL(), 1, task, "write", {"path": "a.py", "content": "x = 1\n"}))
        assert "ALREADY WRITTEN" in r_dup_w

        # 1st read succeeds; identical 2nd read is blocked
        assert asyncio.run(h._run_llm_tool(FakeCL(), 1, task, "read", {"path": "a.py"})) == "ok"
        r_dup_r = asyncio.run(h._run_llm_tool(FakeCL(), 1, task, "read", {"path": "a.py"}))
        assert "ALREADY READ" in r_dup_r

        # Writing different content succeeds AND invalidates the read guard for a.py
        assert asyncio.run(h._run_llm_tool(FakeCL(), 1, task, "write", {"path": "a.py", "content": "x = 2\n"})) == "ok"
        assert asyncio.run(h._run_llm_tool(FakeCL(), 1, task, "read", {"path": "a.py"})) == "ok"
    finally:
        h.shutdown()


def test_completion_gate_caps_retries_and_is_tool_aware(tmp_path):
    from erebor.config import AgentType, LLMConfig
    from erebor.llm import ChatResult

    cfg = AgentConfig(
        llm=LLMConfig(api_key="test-key", model="test-model"),
        max_loop_iterations=5,
        agent_types=[AgentType(id="research", name="R", description="d", system_prompt="p", tools=["read", "write"])],
    )
    h = AgentHarness(cfg, name="t", workdir=str(tmp_path / "gate"))
    gate_prompts: list[str] = []
    gate_kwargs: list[dict] = []

    class FakeLLM:
        last_finish_reason = "stop"
        last_from_reasoning = False

        def chat_tools(self, messages, tools, **_kw):
            return ChatResult(content="Draft answer with full derivations.", tool_calls=[])

        def chat(self, messages, **kw):
            gate_prompts.append(messages[-1]["content"])
            gate_kwargs.append(kw)
            return "NO"

    class FakeCL:
        async def tool(self, *a, **k):
            return "{}"

    h.llm = FakeLLM()  # type: ignore[assignment]
    task = {"id": 9, "title": "T9", "description": "Check theorem", "required_agent_type": "research", "difficulty": "easy"}
    try:
        out = asyncio.run(h._work(FakeCL(), task, 9, [], ""))
        assert "Draft answer" in out
        # Gate was called only ONCE (capped at 1 retry instead of looping 5 times)
        assert len(gate_prompts) == 1
        assert "do NOT have an `execute` tool" in gate_prompts[0]
        assert gate_kwargs[0].get("max_tokens") == 256
        assert gate_kwargs[0].get("reasoning_effort") == "low"
    finally:
        h.shutdown()


def test_completion_gate_truncated_reasoning_does_not_reject(tmp_path):
    from erebor.config import AgentType, LLMConfig
    from erebor.llm import ChatResult

    cfg = AgentConfig(
        llm=LLMConfig(api_key="test-key", model="test-model"),
        max_loop_iterations=3,
        agent_types=[AgentType(id="research", name="R", description="d", system_prompt="p", tools=["read"])],
    )
    h = AgentHarness(cfg, name="t", workdir=str(tmp_path / "gate-trunc"))
    turns = 0

    class FakeLLM:
        last_finish_reason = "stop"
        last_from_reasoning = False

        def chat_tools(self, messages, tools, **_kw):
            nonlocal turns
            turns += 1
            return ChatResult(content="Finished answer.", tool_calls=[])

        def chat(self, messages, **_kw):
            self.last_from_reasoning = True
            return "The user wants to know if the task is complete..."

    class FakeCL:
        async def tool(self, *a, **k):
            return "{}"

    h.llm = FakeLLM()  # type: ignore[assignment]
    task = {"id": 10, "title": "T10", "description": "Check", "required_agent_type": "research", "difficulty": "easy"}
    try:
        out = asyncio.run(h._work(FakeCL(), task, 10, [], ""))
        assert out == "Finished answer."
        assert turns == 1  # did NOT trigger an unnecessary retry
    finally:
        h.shutdown()


def test_format_kg_response_caps_hub_edges_without_mid_json_truncation():
    from erebor.agent_loop import _format_kg_response

    hub = {
        "name": "α",
        "kind": "Symbol",
        "source_task_id": 7,
        "summary": "target miscoverage level in (0, 1)",
        "outgoing": [{"relation": "DEFINES", "target_kind": "Theorem", "target": f"Thm {i}", "detail": ""} for i in range(20)],
        "incoming": [{"relation": "USES_SYMBOL", "source_kind": "Algorithm", "source": f"Algo {i}"} for i in range(45)],
    }
    other = {
        "name": "NexCP",
        "kind": "Algorithm",
        "source_task_id": 13,
        "summary": "Weighted split conformal prediction",
        "outgoing": [],
        "incoming": [],
    }
    text = _format_kg_response({"stats": {"nodes": 2400, "edges": 4100}, "count": 2, "nodes": [hub, other]})
    assert len(text) < 4000
    assert "KG (2400 nodes, 4100 edges; 2 matched):" in text
    assert "(+14 more outgoing)" in text
    assert "(+39 more incoming)" in text
    assert "- [Algorithm] NexCP [task #13]: Weighted split conformal prediction" in text


def test_tool_dedup_guard_blocks_duplicate_execute_until_write():
    from erebor.agent_workspace import ToolDedupGuard

    guard = ToolDedupGuard()
    code = "print('benchmark ok')"
    # First execute is allowed
    assert guard.check_and_record(7, "execute", {"code": code}) is None
    # Exact repeat without intervening file write is blocked
    blocked = guard.check_and_record(7, "execute", {"code": code})
    assert blocked is not None and "ALREADY EXECUTED" in blocked
    # After a workspace file is written, re-executing the same command is allowed again
    assert guard.check_and_record(7, "write", {"path": "bench.py", "content": "x = 1"}) is None
    assert guard.check_and_record(7, "execute", {"code": code}) is None


def test_completion_gate_accepts_non_no_chatter(tmp_path):
    from erebor.config import AgentType, LLMConfig
    from erebor.llm import ChatResult

    cfg = AgentConfig(
        llm=LLMConfig(api_key="test-key", model="test-model"),
        max_loop_iterations=3,
        agent_types=[AgentType(id="research", name="R", description="d", system_prompt="p", tools=["read"])],
    )
    h = AgentHarness(cfg, name="t", workdir=str(tmp_path / "gate-chatter"))
    turns = 0

    class FakeLLM:
        last_finish_reason = "stop"
        last_from_reasoning = False

        def chat_tools(self, messages, tools, **_kw):
            nonlocal turns
            turns += 1
            return ChatResult(content="Complete verified benchmark.", tool_calls=[])

        def chat(self, messages, **_kw):
            # Model emitted meta-chatter into content (from_reasoning=False) instead of bare YES/NO
            return "WE NEED ANSWER EXACTLY ONE WORD. NEED AS..."

    class FakeCL:
        async def tool(self, *a, **k):
            return "{}"

    h.llm = FakeLLM()  # type: ignore[assignment]
    task = {"id": 7, "title": "T7", "description": "Bench", "required_agent_type": "research", "difficulty": "medium"}
    try:
        out = asyncio.run(h._work(FakeCL(), task, 7, [], ""))
        assert out == "Complete verified benchmark."
        assert turns == 1
    finally:
        h.shutdown()


def test_podman_image_failure_releases_task_without_marking_failed(tmp_path, monkeypatch):
    import subprocess
    from erebor.config import AgentType, PodmanConfig
    from erebor.llm import ChatResult, ChatToolCall

    cfg = AgentConfig(
        llm=LLMConfig(api_key="x", base_url="http://llm.test/v1"),
        podman=PodmanConfig(images={"default": "bad-image:missing"}),
        agent_types=[AgentType(id="code", name="Code", description="d", system_prompt="p", tools=["execute"])],
    )
    h = AgentHarness(cfg, name="w-img", workdir=str(tmp_path / "w-img"))
    llm_turns = 0

    class FakeLLM:
        last_finish_reason = "stop"
        last_from_reasoning = False

        def chat_tools(self, messages, tools, **_kw):
            nonlocal llm_turns
            llm_turns += 1
            return ChatResult(
                content="",
                tool_calls=[ChatToolCall(id="c1", name="execute", arguments={"code": "print(1)"})],
            )

        def chat(self, messages, **_kw):
            return "YES"

    monkeypatch.setattr(
        subprocess,
        "run",
        lambda cmd, **kw: subprocess.CompletedProcess(
            cmd, 125, "", 'Error: short-name "bad-image:missing" did not resolve to an alias'
        ),
    )

    class CodeClient(_FakeClient):
        async def tool(self, name: str, **kwargs: object) -> str:
            if name == "claim_task":
                self.calls.append((name, kwargs))
                return json.dumps(
                    {
                        "claimed": True,
                        "task": {"id": 11, "title": "Run code", "description": "d", "required_agent_type": "code"},
                        "workdir": str(tmp_path / "t11"),
                        "lease_ttl": 240000.0,
                    }
                )
            return await super().tool(name, **kwargs)

    h.llm = FakeLLM()  # type: ignore[assignment]
    client = CodeClient()
    try:
        handled = asyncio.run(h._run_once(client))
        assert handled is False
        assert llm_turns == 1  # aborted immediately; LLM never got a turn to write podman error into result
        assert _bool("release_task", client.calls)  # returned to queue, NOT marked failed
        assert not _bool("mark_failed", client.calls)
        assert not _bool("submit_result", client.calls)
        assert h._llm_backoff_until > 0
    finally:
        h.shutdown()


def test_podman_script_nonzero_allows_retry_and_succeeds_when_fixed(tmp_path, monkeypatch):
    import subprocess
    from erebor.config import AgentType
    from erebor.llm import ChatResult, ChatToolCall

    cfg = AgentConfig(
        llm=LLMConfig(api_key="x", base_url="http://llm.test/v1"),
        agent_types=[AgentType(id="code", name="Code", description="d", system_prompt="p", tools=["execute"])],
    )
    h = AgentHarness(cfg, name="w-retry", workdir=str(tmp_path / "w-retry"))

    exec_outcomes = iter([
        subprocess.CompletedProcess(["podman"], 1, "", "Traceback (most recent call last):\nNameError: x\n"),
        subprocess.CompletedProcess(["podman"], 0, "42\n", ""),
    ])
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: next(exec_outcomes))

    class RetryLLM:
        last_finish_reason = "stop"
        last_from_reasoning = False

        def __init__(self) -> None:
            self.turns = 0

        def chat_tools(self, messages, tools, **_kw):
            self.turns += 1
            if self.turns == 1:
                return ChatResult(content="", tool_calls=[ChatToolCall(id="e1", name="execute", arguments={"code": "print(x)"})])
            if self.turns == 2:
                return ChatResult(content="", tool_calls=[ChatToolCall(id="e2", name="execute", arguments={"code": "print(42)"})])
            return ChatResult(content="Verified output: 42", tool_calls=[])

        def chat(self, messages, **_kw):
            return "YES"

    class CodeClient(_FakeClient):
        async def tool(self, name: str, **kwargs: object) -> str:
            if name == "claim_task":
                self.calls.append((name, kwargs))
                return json.dumps(
                    {
                        "claimed": True,
                        "task": {"id": 12, "title": "Fix script", "description": "d", "required_agent_type": "code"},
                        "workdir": str(tmp_path / "t12"),
                        "lease_ttl": 240000.0,
                    }
                )
            return await super().tool(name, **kwargs)

    h.llm = RetryLLM()  # type: ignore[assignment]
    client = CodeClient()
    try:
        asyncio.run(h._run_once(client))
        assert _bool("submit_result", client.calls)
        assert not _bool("mark_failed", client.calls)
    finally:
        h.shutdown()


def test_podman_unrecovered_nonzero_exit_marks_task_failed(tmp_path, monkeypatch):
    import subprocess
    from erebor.config import AgentType
    from erebor.llm import ChatResult, ChatToolCall

    cfg = AgentConfig(
        llm=LLMConfig(api_key="x", base_url="http://llm.test/v1"),
        agent_types=[AgentType(id="code", name="Code", description="d", system_prompt="p", tools=["execute"])],
    )
    h = AgentHarness(cfg, name="w-fail", workdir=str(tmp_path / "w-fail"))
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda cmd, **kw: subprocess.CompletedProcess(
            cmd, 1, "", "Traceback (most recent call last):\nValueError: bad input\n"
        ),
    )

    class GiveUpLLM:
        last_finish_reason = "stop"
        last_from_reasoning = False

        def __init__(self) -> None:
            self.turns = 0

        def chat_tools(self, messages, tools, **_kw):
            self.turns += 1
            if self.turns == 1:
                return ChatResult(content="", tool_calls=[ChatToolCall(id="e1", name="execute", arguments={"code": "raise ValueError('bad input')"})])
            # Tries to submit result despite non-zero exit code (both before and after nudge)
            return ChatResult(content="Execution failed with ValueError, here is my summary anyway.", tool_calls=[])

        def chat(self, messages, **_kw):
            return "YES"

    class CodeClient(_FakeClient):
        async def tool(self, name: str, **kwargs: object) -> str:
            if name == "claim_task":
                self.calls.append((name, kwargs))
                return json.dumps(
                    {
                        "claimed": True,
                        "task": {"id": 13, "title": "Broken script", "description": "d", "required_agent_type": "code"},
                        "workdir": str(tmp_path / "t13"),
                        "lease_ttl": 240000.0,
                    }
                )
            return await super().tool(name, **kwargs)

    h.llm = GiveUpLLM()  # type: ignore[assignment]
    client = CodeClient()
    try:
        asyncio.run(h._run_once(client))
        assert _bool("mark_failed", client.calls)
        assert not _bool("submit_result", client.calls)
        assert not _bool("release_task", client.calls)
        fail_detail = next(kw["detail"] for n, kw in client.calls if n == "mark_failed")
        assert "exit_code=1" in str(fail_detail)
    finally:
        h.shutdown()


def test_llm_connection_error_auto_pauses_polls_and_auto_resumes(tmp_path):
    from erebor.store.db import TaskStore

    store = TaskStore(tmp_path / "recover.db")
    store.start_run("Test auto-resume?")
    cfg = AgentConfig(llm=LLMConfig(api_key="x", base_url="http://llm.test/v1", model="test-m"))
    h = AgentHarness(cfg, name="w-rec", workdir=str(tmp_path / "w-rec"))

    ping_outcomes = iter([LLMConnectionError("http://llm.test/v1", "still 402", status_code=402), None])

    class RecoverLLM:
        config = cfg.llm

        def ping(self, timeout: float = 8.0) -> None:
            res = next(ping_outcomes)
            if isinstance(res, Exception):
                raise res

    class StoreBackedClient(_FakeClient):
        async def tool(self, name: str, **kwargs: object) -> str:
            self.calls.append((name, kwargs))
            if name == "pause_run":
                paused, rs = store.pause_run(auto=bool(kwargs.get("auto")), reason=str(kwargs.get("reason") or ""))
                return json.dumps({"ok": True, "paused": paused, "auto_paused": rs.auto_paused, "status": rs.status})
            if name == "resume_run":
                resumed, rs = store.resume_or_start_run(auto_only=bool(kwargs.get("auto_only")))
                return json.dumps({"ok": True, "resumed": resumed, "status": rs.status})
            return await super().tool(name, **kwargs)

        async def resource(self, uri: str) -> str:
            if uri == "erebor://run":
                rs = store.get_run()
                return json.dumps({"status": rs.status, "auto_paused": rs.auto_paused, "pause_reason": rs.pause_reason})
            return "{}"

    llm = RecoverLLM()
    client = StoreBackedClient()
    try:
        err = LLMConnectionError("http://llm.test/v1", "Error code: 402 - insufficient credits", status_code=402)
        asyncio.run(h._handle_llm_connection_error(client, 7, err, llm_client=llm))  # type: ignore[arg-type]

        rs = store.get_run()
        assert rs.status == "paused"
        assert rs.auto_paused is True
        assert "402" in rs.pause_reason

        # Probe 1: ping still fails -> stays paused
        h._llm_next_probe_at = 0.0
        assert asyncio.run(h._maybe_poll_llm_recovery(client)) is False
        assert store.get_run().status == "paused"

        # Probe 2: ping succeeds -> auto-resumes run and clears backoff
        h._llm_next_probe_at = 0.0
        assert asyncio.run(h._maybe_poll_llm_recovery(client)) is True
        rs2 = store.get_run()
        assert rs2.status == "running"
        assert rs2.auto_paused is False
        assert h._llm_backoff_until == 0.0

        # Manual pause (auto=False) must NEVER be overridden by auto_only resume
        paused, _ = store.pause_run(auto=False)
        assert paused is True
        resumed, rs3 = store.resume_or_start_run(auto_only=True)
        assert resumed is False
        assert rs3.status == "paused"
    finally:
        h.shutdown()


def test_podman_preflight_and_recovery_auto_pause(tmp_path):
    from erebor.config import PodmanConfig
    from erebor.podman_runner import PodmanImageError
    from erebor.store.db import TaskStore

    store = TaskStore(tmp_path / "podman_rec.db")
    store.start_run("Podman preflight test")
    cfg = AgentConfig(
        daemon_endpoint="http://127.0.0.1:8000/mcp",
        podman=PodmanConfig(images={"default": "localhost/erebor-sandbox:latest"}),
    )
    h = AgentHarness(cfg, name="agent-podman", workdir=str(tmp_path))

    check_outcomes = iter([
        PodmanImageError("image missing", exit_code=125, image="localhost/erebor-sandbox:latest"),
        PodmanImageError("still missing", exit_code=125, image="localhost/erebor-sandbox:latest"),
        None,
    ])

    def _fake_check_image(agent_type=None):
        res = next(check_outcomes)
        if isinstance(res, Exception):
            raise res

    h.podman.check_image = _fake_check_image  # type: ignore[method-assign]

    class StoreBackedClient(_FakeClient):
        async def tool(self, name: str, **kwargs: object) -> str:
            self.calls.append((name, kwargs))
            if name == "pause_run":
                paused, rs = store.pause_run(auto=bool(kwargs.get("auto")), reason=str(kwargs.get("reason") or ""))
                return json.dumps({"ok": True, "paused": paused, "auto_paused": rs.auto_paused, "status": rs.status})
            if name == "resume_run":
                resumed, rs = store.resume_or_start_run(auto_only=bool(kwargs.get("auto_only")))
                return json.dumps({"ok": True, "resumed": resumed, "status": rs.status})
            return await super().tool(name, **kwargs)

        async def resource(self, uri: str) -> str:
            if uri == "erebor://run":
                rs = store.get_run()
                return json.dumps({"status": rs.status, "auto_paused": rs.auto_paused, "pause_reason": rs.pause_reason})
            return "{}"

    client = StoreBackedClient()
    try:
        # Startup preflight fails -> auto-pauses run immediately
        asyncio.run(h._preflight_podman_images(client))  # type: ignore[arg-type]
        rs = store.get_run()
        assert rs.status == "paused"
        assert rs.auto_paused is True
        assert "preflight" in rs.pause_reason.lower()

        # Probe 1: still missing -> stays paused (returns True to keep waiting)
        h._podman_next_probe_at = 0.0
        assert asyncio.run(h._maybe_poll_podman_recovery(client)) is True  # type: ignore[arg-type]
        assert store.get_run().status == "paused"

        # Probe 2: image built/available -> auto-resumes run and clears pause state
        h._podman_next_probe_at = 0.0
        assert asyncio.run(h._maybe_poll_podman_recovery(client)) is False  # type: ignore[arg-type]
        rs2 = store.get_run()
        assert rs2.status == "running"
        assert rs2.auto_paused is False
        assert h._paused_podman_agent_type is None
    finally:
        h.shutdown()


def test_requeued_code_task_auto_injects_root_cause_debugger(tmp_path):
    from erebor.config import AgentType

    code_type = AgentType(
        id="code",
        name="Code",
        description="Code agent",
        system_prompt="Code role.",
        tools=["read", "write", "execute"],
        skills=["code_rigor_check"],
        available_skills=[
            {
                "name": "root-cause-debugger",
                "description": "Isolate root cause before editing.",
                "content": "DEBUG MANDATE: isolate the exact failing line before patching.",
            }
        ],
    )
    cfg = AgentConfig(daemon_endpoint="http://127.0.0.1:8000/mcp", agent_types=[code_type])
    h = AgentHarness(cfg, name="agent-dbg", workdir=str(tmp_path))
    try:
        # Fresh attempt (requeue_count=0): remains on-demand, not eagerly injected
        msgs0, _ = h._build_initial_messages(
            {"title": "T", "description": "D", "required_agent_type": "code", "requeue_count": 0},
            context=[],
        )
        assert "AUTO-INJECTED RETRY SKILL" not in msgs0[0]["content"]
        assert "root-cause-debugger" in h._current_on_demand_skills

        # Requeued attempt (requeue_count=1): eagerly injected into system prompt
        msgs1, _ = h._build_initial_messages(
            {"title": "T", "description": "D", "required_agent_type": "code", "requeue_count": 1},
            context=[],
        )
        assert "AUTO-INJECTED RETRY SKILL (root-cause-debugger)" in msgs1[0]["content"]
        assert "DEBUG MANDATE: isolate the exact failing line before patching." in msgs1[0]["content"]
        assert "root-cause-debugger" not in h._current_on_demand_skills
    finally:
        h.shutdown()


def test_raw_tool_call_leakage_and_short_result_trigger_recovery(tmp_path):
    from erebor.config import AgentType, LLMConfig
    from erebor.llm import ChatResult

    atype = AgentType(
        id="research",
        name="Research",
        description="Research",
        system_prompt="Research role.",
        tools=["read"],
    )
    cfg = AgentConfig(
        daemon_endpoint="http://127.0.0.1:8000/mcp",
        llm=LLMConfig(api_key="sk-test", model="test-model"),
        agent_types=[atype],
    )
    h = AgentHarness(cfg, name="agent-raw", workdir=str(tmp_path))

    # Turn 1: raw <tool_call> markup in plain text -> nudged
    # Turn 2: too-short 12-char stub ("All done ok.") -> completion gate YES -> falls through to AGENT_FINALIZE_PROMPT
    tool_turns = iter([
        ChatResult(content="<tool_call>read<arg_key>path</arg_key></tool_call>", tool_calls=[]),
        ChatResult(content="All done ok.", tool_calls=[]),
    ])
    chat_turns = iter([
        "YES",
        "Complete synthesized final deliverable with all required evidence, equations, and verification details exceeding eighty characters.",
    ])

    class FakeLLM:
        config = cfg.llm
        last_finish_reason = "stop"
        last_from_reasoning = False

        def chat_tools(self, messages, tools, **kw):
            return next(tool_turns)

        def chat(self, messages, **kw):
            return next(chat_turns)

    h.llm = FakeLLM()  # type: ignore[assignment]
    client = _FakeClient()
    try:
        out = asyncio.run(
            h._work(
                client,  # type: ignore[arg-type]
                {"id": 1, "title": "T", "description": "D", "required_agent_type": "research", "difficulty": "medium"},
                1,
                context=[],
                resume="",
            )
        )
        assert "<tool_call>" not in out
        assert "Complete synthesized final deliverable" in out
    finally:
        h.shutdown()


def test_agent_inherits_per_difficulty_llms_from_daemon(tmp_path):
    from erebor.config import LLMConfig, serialize_llm_by_difficulty

    # Worker has only a default [llm] plus a local override for 'easy'
    cfg = AgentConfig(
        daemon_endpoint="http://127.0.0.1:8000/mcp",
        llm=LLMConfig(api_key="sk-worker", base_url="http://worker.test/v1", model="worker-default"),
        llm_by_difficulty={
            "easy": LLMConfig(api_key="sk-worker", base_url="http://worker.test/v1", model="local-easy"),
        },
    )
    h = AgentHarness(cfg, name="agent-sync", workdir=str(tmp_path))
    try:
        synced = serialize_llm_by_difficulty(
            {
                "easy": LLMConfig(api_key="sk-orch", base_url="http://orch.test/v1", model="daemon-easy"),
                "medium": LLMConfig(api_key="sk-orch", base_url="http://orch.test/v1", model="daemon-medium"),
                "hard": LLMConfig(api_key="", base_url="", model="daemon-hard", reasoning_effort="high"),
            }
        )
        h._merge_daemon_llm_by_difficulty(synced)

        _, c_easy = h._llm_for_task({"difficulty": "easy"})
        _, c_med = h._llm_for_task({"difficulty": "medium"})
        _, c_hard = h._llm_for_task({"difficulty": "hard"})
        # Local override preserved for easy; medium & hard inherited from daemon (blank api_key falls back to worker)
        assert c_easy.model == "local-easy"
        assert c_med.model == "daemon-medium"
        assert c_med.api_key == "sk-orch"
        assert c_hard.model == "daemon-hard"
        assert c_hard.api_key == "sk-worker"
        assert c_hard.reasoning_effort == "high"
    finally:
        h.shutdown()


def test_compact_tool_history_preserves_recent_turns_and_skills():
    import json
    from erebor.agent_loop import _compact_tool_history

    big_script = "print('step')\n" * 200  # ~2,600 chars
    big_output = "exit_code: 0\n" + ("row data " * 300) + "\nFINAL_SUMMARY: ok"
    big_skill = "# Skill: proof_sanity_check\n\n" + ("check rule " * 200)
    big_write = "x = 1\n" * 200

    messages = [
        {"role": "system", "content": "S" * 5000},
        {"role": "user", "content": "U" * 5000},
        # Turn 1 (old): load_skill -> must NOT be compacted
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "load_skill", "arguments": json.dumps({"name": "proof_sanity_check"})}}],
        },
        {"role": "tool", "tool_call_id": "c1", "content": big_skill},
        # Turn 2 (old): execute -> both code arg and tool output should be compacted
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "execute", "arguments": json.dumps({"code": big_script})}}],
        },
        {"role": "tool", "tool_call_id": "c2", "content": big_output},
        # Turn 3 (old): write -> content arg compacted, path preserved
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "c3", "type": "function", "function": {"name": "write", "arguments": json.dumps({"path": "bench.py", "content": big_write})}}],
        },
        {"role": "tool", "tool_call_id": "c3", "content": "wrote bench.py"},
        # Turn 4 (recent): execute -> must remain verbatim
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "c4", "type": "function", "function": {"name": "execute", "arguments": json.dumps({"code": big_script})}}],
        },
        {"role": "tool", "tool_call_id": "c4", "content": big_output},
    ]

    saved = _compact_tool_history(messages, keep_recent_turns=1)
    assert saved > 4000
    # System + initial user prompt untouched
    assert len(messages[0]["content"]) == 5000
    assert len(messages[1]["content"]) == 5000
    # load_skill output untouched
    assert messages[3]["content"] == big_skill
    # Turn 2 execute args compacted to valid JSON & output compacted keeping head + tail
    c2_args = json.loads(messages[4]["tool_calls"][0]["function"]["arguments"])
    assert "compacted earlier execute script" in c2_args["code"]
    assert messages[5]["content"].startswith("exit_code: 0")
    assert "FINAL_SUMMARY: ok" in messages[5]["content"]
    assert "compacted" in messages[5]["content"]
    # Turn 3 write preserves path and compacts content
    c3_args = json.loads(messages[6]["tool_calls"][0]["function"]["arguments"])
    assert c3_args["path"] == "bench.py"
    assert "compacted earlier write content" in c3_args["content"]
    # Turn 4 (recent) completely untouched
    c4_args = json.loads(messages[8]["tool_calls"][0]["function"]["arguments"])
    assert c4_args["code"] == big_script
    assert messages[9]["content"] == big_output
    # Second call is idempotent (0 additional chars saved)
    assert _compact_tool_history(messages, keep_recent_turns=1) == 0


def test_requeued_planner_auto_injects_root_cause_debugger(tmp_path):
    from erebor.config import AgentType

    planner_type = AgentType(
        id="planner",
        name="Planner",
        description="Planner",
        system_prompt="Planner role.",
        tools=["read", "write", "execute"],
        skills=["proof_sanity_check"],
        available_skills=[
            {
                "name": "root-cause-debugger",
                "description": "Isolate root cause before editing.",
                "content": "DEBUG MANDATE: 2-attempt cap.",
            }
        ],
    )
    cfg = AgentConfig(daemon_endpoint="http://127.0.0.1:8000/mcp", agent_types=[planner_type])
    h = AgentHarness(cfg, name="agent-plan-dbg", workdir=str(tmp_path))
    try:
        msgs1, _ = h._build_initial_messages(
            {"title": "T", "description": "D", "required_agent_type": "planner", "requeue_count": 1},
            context=[],
        )
        assert "AUTO-INJECTED RETRY SKILL (root-cause-debugger)" in msgs1[0]["content"]
        assert "DEBUG MANDATE: 2-attempt cap." in msgs1[0]["content"]
        assert "root-cause-debugger" not in h._current_on_demand_skills
    finally:
        h.shutdown()


def test_write_non_code_file_after_execute_does_not_nudge_rerun(monkeypatch, tmp_path):
    from erebor.config import AgentType, LLMConfig
    from erebor.llm import ChatResult, ChatToolCall
    import erebor.tools as tools_mod

    monkeypatch.setattr(tools_mod, "run_tool", lambda tc, ctx, args: "exit_code: 0\nALL ASSERTIONS PASSED\n")

    code_type = AgentType(
        id="code",
        name="Code",
        description="Code",
        system_prompt="Code role.",
        tools=["read", "write", "execute"],
    )
    cfg = AgentConfig(
        llm=LLMConfig(api_key="sk-test", model="test-model"),
        agent_types=[code_type],
        max_loop_iterations=4,
        max_tool_turns=10,
    )
    h = AgentHarness(cfg, name="agent-nudge", workdir=str(tmp_path))
    nudges: list[str] = []

    class FakeLLM:
        last_finish_reason = "tool_calls"
        last_from_reasoning = False
        step = 0

        def chat_tools(self, messages, tools, **_kw):
            self.step += 1
            if self.step == 1:
                return ChatResult(
                    content="",
                    tool_calls=[ChatToolCall(id="t1", name="execute", arguments={"code": "print('ok')"})],
                )
            if self.step == 2:
                return ChatResult(
                    content="",
                    tool_calls=[ChatToolCall(id="t2", name="write", arguments={"path": "summary.csv", "content": "a,b\n1,2\n"})],
                )
            self.last_finish_reason = "stop"
            return ChatResult(content="Final concise summary referencing summary.csv.", tool_calls=[])

        def chat(self, messages, **_kw):
            self.last_finish_reason = "stop"
            self.last_from_reasoning = False
            if "Reply YES or NO" in messages[-1]["content"]:
                return "YES"
            return "Final concise summary referencing summary.csv."

    class FakeCL:
        async def tool(self, name, **kw):
            if name == "task_activity" and kw.get("stage") == "nudge":
                nudges.append(kw.get("message", ""))
            return "{}"

    h.llm = FakeLLM()  # type: ignore[assignment]
    try:
        out = asyncio.run(
            h._work(FakeCL(), {"id": 5, "title": "T", "description": "D", "required_agent_type": "code", "difficulty": "easy"}, 5, [])
        )
    finally:
        h.shutdown()

    assert "summary.csv" in out
    assert not any("run execute before finishing" in n for n in nudges)


def test_tool_dedup_guard_escalates_repeated_noop_write():
    from erebor.agent_workspace import ToolDedupGuard

    guard = ToolDedupGuard()
    args = {"path": "trap_check.py", "content": "print(1)\n"}
    assert guard.check_and_record(7, "write", args) is None
    first_dup = guard.check_and_record(7, "write", args)
    second_dup = guard.check_and_record(7, "write", args)
    assert first_dup is not None
    assert second_dup is not None
    assert "REPEATED NO-OP WRITE" in second_dup
    assert first_dup != second_dup

    exec_args = {"code": "exec(open('/work/trap_check.py').read())"}
    assert guard.check_and_record(7, "execute", exec_args) is None
    exec_dup = guard.check_and_record(7, "execute", exec_args)
    assert exec_dup is not None
    assert "ALREADY EXECUTED" in exec_dup


def test_failed_task_uploads_staged_artefacts_before_mark_failed(tmp_path):
    from pathlib import Path
    from erebor.podman_runner import PodmanError

    staged_dir = tmp_path / "staged"
    staged_dir.mkdir()

    class _FailClient:
        def __init__(self) -> None:
            self.calls: list[tuple[str, dict]] = []

        async def tool(self, tool_name: str, **kwargs: object) -> str:
            self.calls.append((tool_name, kwargs))
            if tool_name == "claim_task":
                return json.dumps(
                    {
                        "claimed": True,
                        "task": {"id": 19, "title": "Code fail", "description": "d", "required_agent_type": "code"},
                        "workdir": str(staged_dir),
                        "lease_ttl": 240000.0,
                    }
                )
            if tool_name == "search_context":
                return "[]"
            return "{}"

    cfg = AgentConfig(llm=LLMConfig(api_key="x", base_url="http://llm.test/v1"))
    harness = AgentHarness(cfg, name="test", workdir=str(tmp_path / "ws"))

    async def _fail_after_writing(c, task, tid, context, resume=""):
        assert harness._current_workdir is not None
        Path(harness._current_workdir, "helper_script.py").write_text("print('staged helper')\n", encoding="utf-8")
        raise PodmanError("Container execution failed with non-zero exit_code=1", exit_code=1, stderr="boom")

    harness._work = _fail_after_writing  # type: ignore[method-assign]
    client = _FailClient()
    try:
        asyncio.run(harness._run_once(client))
    finally:
        harness.shutdown()

    names = [name for name, _ in client.calls]
    assert "mark_failed" in names
    saved_idx = next(
        i
        for i, (name, kw) in enumerate(client.calls)
        if name == "save_artefact" and kw.get("name") == "helper_script.py"
    )
    failed_idx = names.index("mark_failed")
    assert saved_idx < failed_idx
    assert "print('staged helper')" in str(client.calls[saved_idx][1].get("content", ""))


def test_planner_nonzero_exit_preserves_derivation_and_finalizes(tmp_path, monkeypatch):
    from erebor.config import AgentType
    from erebor.llm import ChatResult, ChatToolCall
    from erebor.tools import BUILTIN_TOOLS

    orig_schema, _ = BUILTIN_TOOLS["execute"]
    monkeypatch.setitem(
        BUILTIN_TOOLS,
        "execute",
        (orig_schema, lambda ctx, args: "exit_code: 1\nAssertionError: bound failed at n=7"),
    )

    cfg = AgentConfig(
        llm=LLMConfig(api_key="x", base_url="http://llm.test/v1"),
        agent_types=[
            AgentType(
                id="planner",
                name="Planner",
                description="Plan and derive",
                system_prompt="You are a planner.",
                tools=["execute", "write"],
            )
        ],
    )
    monkeypatch.setattr(cfg, "max_tool_turns_for_difficulty", lambda _d=None: 1)

    class _PlannerLLM:
        def __init__(self) -> None:
            self.last_finish_reason = "stop"
            self.final_messages = None

        def chat_tools(self, messages, tools, **kw):
            return ChatResult(
                content="",
                tool_calls=[ChatToolCall(id="c1", name="execute", arguments={"code": "assert False"})],
            )

        def chat_stream(self, messages, on_delta=None, **kw):
            self.final_messages = list(messages)
            out = "## Derivation\nProof draft; sanity check hit AssertionError at n=7."
            if on_delta:
                on_delta(out)
            return out

        def chat(self, messages, **kw):
            if str(messages[-1].get("content", "")).startswith("Is the task complete?"):
                return "YES"
            self.final_messages = list(messages)
            return "## Derivation\nProof draft; sanity check hit AssertionError at n=7."

    class _StubClient:
        async def tool(self, tool_name: str, **kwargs: object) -> str:
            return "{}"

    harness = AgentHarness(cfg, name="planner-test", workdir=str(tmp_path))
    fake_llm = _PlannerLLM()
    harness.llm = fake_llm  # type: ignore[assignment]
    harness._current_workdir = str(tmp_path)

    task = {"id": 7, "title": "Derive threshold", "description": "d", "required_agent_type": "planner", "difficulty": "medium"}
    try:
        out = asyncio.run(harness._work(_StubClient(), task, 7, []))
    finally:
        harness.shutdown()

    assert "Proof draft" in out
    assert fake_llm.final_messages is not None
    assert any(
        "exited with non-zero exit_code=1" in str(m.get("content", ""))
        and "Do NOT claim that the failing check or assertion passed" in str(m.get("content", ""))
        for m in fake_llm.final_messages
    )


def test_duplicate_tool_loop_injects_user_breaker_and_aborts(tmp_path, monkeypatch):
    from erebor.config import AgentType
    from erebor.llm import ChatResult, ChatToolCall

    cfg = AgentConfig(
        llm=LLMConfig(api_key="x", base_url="http://llm.test/v1"),
        agent_types=[
            AgentType(
                id="research",
                name="Research",
                description="Research",
                system_prompt="Research.",
                tools=["write", "read"],
            )
        ],
    )
    monkeypatch.setattr(cfg, "max_tool_turns_for_difficulty", lambda _d=None: 12)

    class _LoopLLM:
        def __init__(self) -> None:
            self.last_finish_reason = "stop"
            self.tool_turns = 0
            self.seen_breaker = False

        def chat_tools(self, messages, tools, **kw):
            self.tool_turns += 1
            if any(
                m.get("role") == "user" and "STOP REPEATING IDENTICAL TOOL CALLS" in str(m.get("content", ""))
                for m in messages
            ):
                self.seen_breaker = True
            return ChatResult(
                content="",
                tool_calls=[ChatToolCall(id=f"c{self.tool_turns}", name="write", arguments={"path": "loop.py", "content": "x = 1\n"})],
            )

        def chat_stream(self, messages, on_delta=None, **kw):
            return "Final summary after loop break."

        def chat(self, messages, **kw):
            if str(messages[-1].get("content", "")).startswith("Is the task complete?"):
                return "YES"
            return "Final summary after loop break."

    class _ActClient:
        def __init__(self) -> None:
            self.acts: list[tuple[str, str]] = []

        async def tool(self, tool_name: str, **kwargs: object) -> str:
            if tool_name == "report_activity":
                self.acts.append((str(kwargs.get("stage")), str(kwargs.get("message"))))
            return "{}"

    harness = AgentHarness(cfg, name="loop-test", workdir=str(tmp_path))
    llm = _LoopLLM()
    harness.llm = llm  # type: ignore[assignment]
    harness._current_workdir = str(tmp_path)
    client = _ActClient()
    task = {"id": 22, "title": "Loop", "description": "d", "required_agent_type": "research", "difficulty": "medium"}
    try:
        out = asyncio.run(harness._work(client, task, 22, []))
    finally:
        harness.shutdown()

    assert "Final summary" in out
    assert llm.seen_breaker is True
    # 1 initial write + 4 consecutive dup blocks = 5 turns (aborted well before cap=12)
    assert llm.tool_turns == 5
    assert any("aborting duplicate tool loop" in msg for stage, msg in client.acts if stage == "nudge")


def test_final_turn_code_edit_grants_one_execute_grace_turn(tmp_path, monkeypatch):
    from erebor.config import AgentType
    from erebor.llm import ChatResult, ChatToolCall
    from erebor.tools import BUILTIN_TOOLS

    exec_runs: list[str] = []

    def _fake_execute(ctx, args):
        from pathlib import Path

        exec_runs.append(str(args.get("code", "")))
        src = Path(ctx.workdir, "sanity.py").read_text(encoding="utf-8")
        if "assert False" in src:
            return "exit_code: 1\nAssertionError: broken"
        return "exit_code: 0\nSANITY OK"

    orig_schema, _ = BUILTIN_TOOLS["execute"]
    monkeypatch.setitem(BUILTIN_TOOLS, "execute", (orig_schema, _fake_execute))

    cfg = AgentConfig(
        llm=LLMConfig(api_key="x", base_url="http://llm.test/v1"),
        agent_types=[
            AgentType(
                id="code",
                name="Code",
                description="Code",
                system_prompt="Code.",
                tools=["read", "write", "execute"],
            )
        ],
    )
    monkeypatch.setattr(cfg, "max_tool_turns_for_difficulty", lambda _d=None: 3)

    class _GraceLLM:
        def __init__(self) -> None:
            self.last_finish_reason = "stop"
            self.turn = 0
            self.grace_tools: list[str] | None = None

        def chat_tools(self, messages, tools, **kw):
            self.turn += 1
            if self.turn == 1:
                return ChatResult(
                    content="",
                    tool_calls=[ChatToolCall(id="t1", name="write", arguments={"path": "sanity.py", "content": "assert False\n"})],
                )
            if self.turn == 2:
                return ChatResult(
                    content="",
                    tool_calls=[ChatToolCall(id="t2", name="execute", arguments={"code": "exec(open('/work/sanity.py').read())"})],
                )
            if self.turn == 3:
                return ChatResult(
                    content="",
                    tool_calls=[ChatToolCall(id="t3", name="write", arguments={"path": "sanity.py", "content": "print('SANITY OK')\n"})],
                )
            self.grace_tools = [t["function"]["name"] for t in tools]
            return ChatResult(
                content="",
                tool_calls=[ChatToolCall(id="t4", name="execute", arguments={"code": "exec(open('/work/sanity.py').read())"})],
            )

        def chat_stream(self, messages, on_delta=None, **kw):
            return "Verified SANITY OK."

        def chat(self, messages, **kw):
            if str(messages[-1].get("content", "")).startswith("Is the task complete?"):
                return "YES"
            return "Verified SANITY OK."

    class _StubClient:
        async def tool(self, tool_name: str, **kwargs: object) -> str:
            return "{}"

    harness = AgentHarness(cfg, name="grace-test", workdir=str(tmp_path))
    llm = _GraceLLM()
    harness.llm = llm  # type: ignore[assignment]
    harness._current_workdir = str(tmp_path)
    task = {"id": 22, "title": "Code fix at cap", "description": "d", "required_agent_type": "code", "difficulty": "hard"}
    try:
        out = asyncio.run(harness._work(_StubClient(), task, 22, []))
    finally:
        harness.shutdown()

    assert "Verified SANITY OK" in out
    assert llm.turn == 4
    assert llm.grace_tools == ["execute"]
    assert len(exec_runs) == 2
    assert harness._last_exec_exit_code == 0















