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

    def fake_complete(messages, tools=None, temperature=0.2):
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




