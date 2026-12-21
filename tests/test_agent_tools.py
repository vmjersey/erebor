from __future__ import annotations

import asyncio

from erebor.agent_loop import AgentHarness
from erebor.config import AgentConfig, LLMConfig, AgentType
from erebor.llm import ChatResult, ChatToolCall


class FakeClient:
    async def tool(self, name, **kwargs):
        return "{}"  # report_activity / save_artefact are fire-and-forget


class FakeLLM:
    def __init__(self) -> None:
        self.last_finish_reason = "stop"
        self.turns = 0
        self.done_reply = "YES"

    def chat_tools(self, messages, tools, temperature=0.2):
        self.turns += 1
        if self.turns == 1:
            return ChatResult(
                content="",
                tool_calls=[
                    ChatToolCall(id="call_1", name="read", arguments={"path": "notes.md"}),
                ],
            )
        # second tool turn: agent reads again / finalizes content
        return ChatResult(content="I combined the findings into a final answer.", tool_calls=[])

    def chat(self, messages, tools=None, temperature=0.2):
        tail = messages[-1]["content"]
        if tail.startswith("Is the task complete?"):
            return self.done_reply
        # the final "written result" request
        return "Final written result here."


def _harness(tmp_path) -> tuple[AgentHarness, FakeLLM]:
    cfg = AgentConfig(
        llm=LLMConfig(api_key="sk-test", base_url="http://localhost:9999/v1"),
        agent_types=[
            AgentType(
                id="research", name="Research", description="", system_prompt="",
                tools=["read", "write"],
            )
        ],
        daemon_endpoint="http://127.0.0.1:9998/mcp",
        tools={},
    )
    h = AgentHarness(cfg, name="t", workdir=str(tmp_path))
    llm = FakeLLM()
    h.llm = llm
    h._current_workdir = str(tmp_path)
    return h, llm


def test_agent_runs_tool_calls_loop_and_returns_final(tmp_path):
    h, llm = _harness(tmp_path)
    task = {"id": 99, "title": "T", "description": "gather evidence", "required_agent_type": "research"}

    async def _drive():
        out = await h._work(FakeClient(), task, 99, [], resume="")
        return out

    result = asyncio.run(_drive())
    assert result == "I combined the findings into a final answer."
    # After the tool loop, the agent already produced a complete draft; redundant finalization is skipped.
    assert llm.turns == 2


def test_agent_tool_loop_caps_runaway_tools(tmp_path):
    cfg = AgentConfig(
        llm=LLMConfig(api_key="sk-test", base_url="http://localhost:9999/v1"),
        agent_types=[
            AgentType(
                id="research", name="Research", description="", system_prompt="",
                tools=["read"],
            )
        ],
        daemon_endpoint="http://127.0.0.1:9998/mcp",
    )
    h = AgentHarness(cfg, name="t", workdir=str(tmp_path))
    h._current_workdir = str(tmp_path)

    class EndlessLLM:
        last_finish_reason = "stop"

        def chat_tools(self, messages, tools, temperature=0.2):
            return ChatResult(content="", tool_calls=[ChatToolCall(id="x", name="read", arguments={"path": "nope.md"})])

        def chat(self, messages, tools=None, temperature=0.2):
            return "NO"

    h.llm = EndlessLLM()
    task = {"id": 1, "title": "T", "description": "d", "required_agent_type": "research"}

    async def _drive():
        return await h._work(FakeClient(), task, 1, [], resume="")

    result = asyncio.run(_drive())
    # tool_turns capped at max(3, max_loop_iterations*3); run returns without hanging
    assert result.strip() != ""

def test_agent_stops_early_when_shutdown_requested(tmp_path):
    """A first Ctrl-C sets _stop; _work observes it and bails before finishing."""
    h, llm = _harness(tmp_path)
    h._stop = True  # shutdown signaled mid-task
    task = {"id": 3, "title": "T", "description": "long task", "required_agent_type": "research"}

    async def _drive():
        return await h._work(FakeClient(), task, 3, [], resume="")

    result = asyncio.run(_drive())
    # With no LLM turns consumed, it returns immediately with whatever it had (empty->placeholder handled by caller)
    assert llm.turns == 0
    assert result == ""


def test_llm_stream_drain_aborts_on_stop(tmp_path):
    """The stream drain loop stops when _stop is set while a stream is in flight."""
    h, llm = _harness(tmp_path)
    h._stop = True
    h._current_tid = 5
    task = {"id": 5, "title": "T", "description": "d", "required_agent_type": "research"}

    async def _drive():
        return await h._llm_stream(FakeClient(), 5, [{"role": "user", "content": "x"}])

    result = asyncio.run(_drive())
    assert result == ""  # abandoned stream returns nothing rather than hanging forever


def test_duplicate_search_query_guard(tmp_path, monkeypatch):
    from erebor.tools import web_search

    calls = {"n": 0}

    def fake_search(ctx, args):
        calls["n"] += 1
        return f"Results for {args['query']}"

    monkeypatch.setattr(web_search, "run_web_search", fake_search)
    # Also patch BUILTIN_TOOLS entry
    from erebor import tools as tools_mod

    orig_schema, orig_fn = tools_mod.BUILTIN_TOOLS["web_search"]
    tools_mod.BUILTIN_TOOLS["web_search"] = (orig_schema, fake_search)
    try:
        h, _llm = _harness(tmp_path)
        task = {"id": 1, "title": "T", "description": "d", "required_agent_type": "research"}

        async def _drive():
            out1 = await h._run_llm_tool(FakeClient(), 1, task, "web_search", {"query": "Barber 2023 NexCP"})
            out2 = await h._run_llm_tool(FakeClient(), 1, task, "web_search", {"query": "  barber   2023 nexcP "})
            return out1, out2

        o1, o2 = asyncio.run(_drive())
        assert "Results for Barber 2023 NexCP" in o1
        assert "ALREADY SEARCHED (web_search)" in o2
        assert calls["n"] == 1
    finally:
        tools_mod.BUILTIN_TOOLS["web_search"] = (orig_schema, orig_fn)


def test_code_agent_nudged_when_write_not_followed_by_execute(tmp_path):
    cfg = AgentConfig(
        llm=LLMConfig(api_key="sk-test", base_url="http://localhost:9999/v1"),
        agent_types=[
            AgentType(
                id="code", name="Code", description="", system_prompt="",
                tools=["read", "write", "execute"],
            )
        ],
        daemon_endpoint="http://127.0.0.1:9998/mcp",
    )
    h = AgentHarness(cfg, name="t", workdir=str(tmp_path))
    h._current_workdir = str(tmp_path)

    class WriteNoExecLLM:
        last_finish_reason = "stop"

        def __init__(self):
            self.turns = 0
            self.seen_nudges: list[str] = []

        def chat_tools(self, messages, tools, temperature=0.2):
            self.turns += 1
            if self.turns == 1:
                return ChatResult(
                    content="",
                    tool_calls=[ChatToolCall(id="w1", name="write", arguments={"path": "sim.py", "content": "print(1)\n"})],
                )
            if self.turns == 2:
                # Tries to finish without calling execute
                return ChatResult(content="Done writing sim.py.", tool_calls=[])
            # Turn 3 should see the nudge
            self.seen_nudges.append(messages[-1]["content"])
            return ChatResult(content="Executed and verified.", tool_calls=[])

        def chat(self, messages, tools=None, temperature=0.2):
            if messages[-1]["content"].startswith("Is the task complete?"):
                return "YES"
            return "Final code + stdout."

    llm = WriteNoExecLLM()
    h.llm = llm
    task = {"id": 7, "title": "Sim", "description": "run sim", "required_agent_type": "code"}

    result = asyncio.run(h._work(FakeClient(), task, 7, [], resume=""))
    assert result == "Executed and verified."
    assert llm.turns == 3
    assert len(llm.seen_nudges) == 1
    assert "modified files with `write`" in llm.seen_nudges[0]


def test_last_execute_log_preserves_prior_successful_run(tmp_path):
    from erebor import tools as tools_mod

    outputs = [
        "exit_code: 0\nstdout:\n" + ("BENCHMARK_ROW " * 60),
        "exit_code: 1\nstderr:\nls: cannot access 'missing'",
    ]
    idx = {"i": 0}

    def fake_exec(ctx, args):
        out = outputs[idx["i"]]
        idx["i"] += 1
        return out

    saved: dict[str, str] = {}

    class RecordingClient:
        async def tool(self, _tool_name, **kwargs):
            if _tool_name == "save_artefact":
                saved[kwargs["name"]] = kwargs["content"]
            return "{}"

    orig_schema, orig_fn = tools_mod.BUILTIN_TOOLS["execute"]
    tools_mod.BUILTIN_TOOLS["execute"] = (orig_schema, fake_exec)
    try:
        h, _llm = _harness(tmp_path)
        task = {"id": 12, "title": "Bench", "description": "run", "required_agent_type": "code"}

        async def _drive():
            c = RecordingClient()
            await h._run_llm_tool(c, 12, task, "execute", {"code": "print('bench')"})
            await h._run_llm_tool(c, 12, task, "execute", {"code": "import os; os.listdir('missing')"})

        asyncio.run(_drive())
        assert "LAST SUBSTANTIVE SUCCESSFUL EXECUTE (exit_code: 0)" in saved["last_execute.log"]
        assert "BENCHMARK_ROW" in saved["last_execute.log"]
        assert "LATEST EXECUTE" in saved["last_execute.log"]
        assert "exit_code: 1" in saved["last_execute.log"]
    finally:
        tools_mod.BUILTIN_TOOLS["execute"] = (orig_schema, orig_fn)


def test_skills_loaded_into_system_prompt(tmp_path):
    custom = tmp_path / "my_skill.md"
    custom.write_text("SKILL: Custom Check\n- Always verify units.\n")
    cfg = AgentConfig(
        llm=LLMConfig(api_key="sk-test", base_url="http://localhost:9999/v1"),
        agent_types=[
            AgentType(
                id="planner",
                name="Planner",
                description="",
                system_prompt="Design algorithms.",
                tools=["read", "write", "execute"],
                skills=["prior_context_check", "proof_sanity_check", "my_skill.md"],
            )
        ],
        config_dir=str(tmp_path),
    )
    h = AgentHarness(cfg, name="t", workdir=str(tmp_path))
    msgs, tools = h._build_initial_messages(
        {"id": 1, "title": "Lemma", "description": "prove bound", "required_agent_type": "planner"},
        [],
    )
    sys_prompt = msgs[0]["content"]
    assert "SKILL: Prior Verified Context Check" in sys_prompt
    assert "SKILL: Proof & Formula Sanity Check" in sys_prompt
    assert "SKILL: Custom Check" in sys_prompt
    assert any(t["function"]["name"] == "execute" for t in tools)


def test_agent_switches_llm_by_task_difficulty(tmp_path):
    cfg = AgentConfig(
        llm=LLMConfig(api_key="sk-base", base_url="http://localhost:9999/v1", model="base-m"),
        llm_by_difficulty={
            "easy": LLMConfig(api_key="sk-base", base_url="http://localhost:9999/v1", model="easy-m"),
            "hard": LLMConfig(api_key="sk-base", base_url="http://localhost:9999/v1", model="hard-m"),
        },
        agent_types=[AgentType(id="planner", name="Planner", description="", system_prompt="", tools=[])],
    )
    h = AgentHarness(cfg, name="t", workdir=str(tmp_path))

    class TagLLM:
        last_finish_reason = "stop"
        def __init__(self, tag):
            self.tag = tag
        def chat_tools(self, messages, tools, temperature=0.2):
            return ChatResult(content=f"result-from-{self.tag}", tool_calls=[])
        def chat(self, messages, tools=None, temperature=0.2):
            if messages[-1]["content"].startswith("Is the task complete?"):
                return "YES"
            return f"result-from-{self.tag}"
        def chat_stream(self, messages, on_delta=None, temperature=0.2):
            return f"result-from-{self.tag}"

    h.llm = TagLLM("base-m")
    h._llm_by_difficulty = {"easy": TagLLM("easy-m"), "hard": TagLLM("hard-m")}

    r_easy = asyncio.run(h._work(FakeClient(), {"id": 1, "title": "E", "description": "d", "required_agent_type": "planner", "difficulty": "easy"}, 1, []))
    r_med = asyncio.run(h._work(FakeClient(), {"id": 2, "title": "M", "description": "d", "required_agent_type": "planner", "difficulty": "medium"}, 2, []))
    r_hard = asyncio.run(h._work(FakeClient(), {"id": 3, "title": "H", "description": "d", "required_agent_type": "planner", "difficulty": "hard"}, 3, []))
    assert r_easy == "result-from-easy-m"
    assert r_med == "result-from-base-m"
    assert r_hard == "result-from-hard-m"


def test_agent_inherits_agent_types_from_daemon(tmp_path):
    cfg = AgentConfig(
        llm=LLMConfig(api_key="sk-base", base_url="http://localhost:9999/v1", model="m"),
        agent_types=[],  # no local [[agent_types]] in agent.toml
    )
    h = AgentHarness(cfg, name="t", workdir=str(tmp_path))
    assert h.agent_types_by_id == {}
    h._merge_daemon_agent_types(
        [
            {
                "id": "research",
                "name": "Research",
                "description": "web",
                "system_prompt": "Find papers.",
                "tools": ["web_search", "fetch_arxiv"],
                "skills": ["prior_context_check"],
            }
        ]
    )
    assert "research" in h.agent_types_by_id
    rt = h.agent_types_by_id["research"]
    assert rt.tools == ["web_search", "fetch_arxiv"]
    assert rt.skills == ["prior_context_check"]
    msgs, tools = h._build_initial_messages(
        {"id": 1, "title": "T", "description": "d", "required_agent_type": "research"},
        [],
    )
    assert "Find papers." in msgs[0]["content"]
    assert "SKILL: Prior Verified Context Check" in msgs[0]["content"]
    assert any(t["function"]["name"] == "fetch_arxiv" for t in tools)


def test_persist_execute_log_attaches_launched_script(tmp_path):
    from erebor.agent_loop import _resolve_executed_script

    h, _ = _harness(tmp_path)
    script = tmp_path / "extremal_comb_check.py"
    script_body = "def bound(n):\n    return n * (n - 1) // 2\nprint(bound(5))\n"
    script.write_text(script_body, encoding="utf-8")

    saved: dict[str, str] = {}

    class RecordingClient:
        async def tool(self, tool_name, **kwargs):
            if tool_name == "save_artefact":
                saved[kwargs["name"]] = kwargs["content"]
            return "{}"

    try:
        asyncio.run(
            h._persist_execute_log(
                RecordingClient(),
                19,
                {"code": "exec(open('/work/extremal_comb_check.py').read())"},
                "exit_code: 0\n10\n",
            )
        )
    finally:
        h.shutdown()

    assert saved["extremal_comb_check.py"] == script_body
    assert "# launcher: exec(open('/work/extremal_comb_check.py').read())" in saved["last_execute.py"]
    assert "def bound(n):" in saved["last_execute.py"]
    assert "exit_code: 0" in saved["last_execute.log"]

    # Reject paths escaping workdir or pointing at read-only parent mounts
    assert _resolve_executed_script("exec(open('/work/../etc/passwd.py').read())", str(tmp_path)) is None
    assert _resolve_executed_script("exec(open('/work/parents/task-1/helper.py').read())", str(tmp_path)) is None


def test_call_search_context_packs_valid_json_within_budget(tmp_path):
    import json

    h, _ = _harness(tmp_path)
    long_hits = [
        {"id": f"task-{i}", "task_id": i, "title": f"Task {i}", "text": ("word " * 550), "distance": 0.25 + i * 0.05}
        for i in range(1, 5)
    ]

    class SearchClient:
        async def tool(self, tool_name, **kwargs):
            if tool_name == "search_context":
                return json.dumps(long_hits)
            return "{}"

    try:
        raw = asyncio.run(h._call_search_context(SearchClient(), {"query": "funnel bound", "k": 4}))
    finally:
        h.shutdown()

    parsed = json.loads(raw)
    assert isinstance(parsed, list)
    assert len(parsed) >= 2
    assert len(raw) <= 8000






