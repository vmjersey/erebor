from __future__ import annotations

import asyncio
import socket
import threading
import time

import pytest

from erebor.client import EreborClient, _loads
from erebor.config import EreborConfig
from erebor.llm import Budget
from erebor.logging import AuditLog
from erebor.mcp_server import EreborServer
from erebor.orchestrator import Orchestrator
from erebor.store.db import TaskStore
from erebor.store.vectors import VectorStore


def _mk_verify(verdict: str, note: str = "ok"):
    """Async _verify stand-in matching the orchestrator's awaited judge signature."""
    async def _verify(task) -> tuple[str, str]:
        return (verdict, note)

    return _verify


class FakeEmbed:
    def embed_query(self, text: str) -> list[float]:
        return [float(len(text))]


def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


@pytest.fixture()
def server_env(tmp_path):
    store = TaskStore(tmp_path / "t.db", audit=AuditLog(tmp_path / "audit.jsonl"))
    vectors = VectorStore(tmp_path / "vs", embedder=FakeEmbed())
    server = EreborServer(store, vectors, Budget())
    port = _free_port()

    def _serve():
        loop = asyncio.new_event_loop()
        loop.run_until_complete(
            server.server.run_streamable_http_async(host="127.0.0.1", port=port, streamable_http_path="/mcp", stateless_http=True)
        )

    threading.Thread(target=_serve, daemon=True).start()
    for _ in range(50):
        try:

            async def _ping():
                async with EreborClient(f"http://127.0.0.1:{port}/mcp").connect():
                    pass

            asyncio.run(_ping())
            break
        except Exception:
            time.sleep(0.1)
    yield {"port": port, "store": store}


def test_orchestrator_decomposes_question(server_env, tmp_path):
    from datetime import datetime, timezone

    port = server_env["port"]
    url = f"http://127.0.0.1:{port}/mcp"
    store = server_env["store"]

    def _arm():
        rs = store.get_run()
        rs.status = "running"
        rs.question = "Is GNN the right tool for tabular data?"
        rs.started_at = datetime.now(timezone.utc).isoformat()
        store.set_run(rs)

    async def _driver():
        _arm()
        orch = Orchestrator(EreborConfig(), poll_interval=0.05)
        orch.url = url
        async with EreborClient(url).connect() as c:
            await orch._tick(c)  # _create_work should decompose
        async with EreborClient(url).connect() as c:
            return _loads(await c.resource("erebor://tasks")) or []

    tasks = asyncio.run(_driver())
    assert len(tasks) >= 3, f"expected decomposition, got {tasks}"
    assert {t["state"] for t in tasks} == {"queued"}  # orchestrator tasks are auto-approved


def test_decompose_fallback_no_llm():
    orch = Orchestrator(EreborConfig())
    sub = asyncio.run(orch._decompose_question("Is GNN the right tool for tabular data?"))
    assert len(sub) >= 3
    assert all(len(s) == 5 for s in sub)  # (title, description, agent_type, depends_on_refs, difficulty)
    assert any("scope" in s[0].lower() for s in sub)


def test_parse_decomposition():
    orch = Orchestrator(EreborConfig())
    text = (
        "TYPE | DIFFICULTY | TITLE | description | depends_on: #k\n"
        "TYPE | TITLE | description | depends_on: #k\n"
        "<think>Let's check N_{C/X} |_C -> N_{X/P^3} |_C = O_C(4)</think>\n"
        "0 -> N_{C/X} |_C -> N_{C/P^3} |_C -> N_{X/P^3} |_C -> 0\n"
        "- research | easy | Survey GNN methods | Find GNN approaches for tabular data. | depends_on: #2\n"
        "- synthesis | hard | Draw conclusion | Synthesize an answer.\n"
        "- reviewer | Verify results | Check correctness | depends_on: #1,#2\n"
        "- exotic | Odd type | A task with an unknown type label\n"
        "junk line\n"
    )
    parsed = orch._parse_decomposition(text)
    assert len(parsed) == 4
    title, desc, atype, refs, diff = parsed[0]
    assert title == "Survey GNN methods"
    assert atype == "research"
    assert refs == {2}
    assert diff == "easy"
    assert any(p[2] == "synthesis" and p[4] == "hard" for p in parsed)
    assert any(p[2] == "reviewer" and p[4] == "medium" for p in parsed)
    # unknown/odd TYPE is mapped to "research" rather than dropped
    assert any(p[0] == "Odd type" and p[2] == "research" and p[4] == "medium" for p in parsed)


def _make_decomposer():
    from erebor.prompts import DECOMPOSE_SYSTEM, EXPAND_SYSTEM

    class _FakeDecomposer:
        def chat(self, messages):
            system = messages[0]["content"]
            if system == DECOMPOSE_SYSTEM:
                return (
                    "research | Root A | do thing a | depends_on: #0\n"
                    "research | Root B | do thing b | depends_on: #0\n"
                    "research | Root C | do thing c | depends_on: #0\n"
                )
            if system == EXPAND_SYSTEM:
                return (
                    "code | Child 1 | build x | depends_on: #2\n"
                    "extraction | Child 2 | pull y | depends_on: #1\n"
                )
            return "APPROVE"

    return _FakeDecomposer()


def test_expansion_builds_dependency_tree_and_respects_ceiling(server_env):
    port = server_env["port"]
    url = f"http://127.0.0.1:{port}/mcp"
    store = server_env["store"]
    _arm_running(store)

    cfg = EreborConfig()
    cfg.max_decomposition_tasks = 9
    cfg.max_decomposition_per_call = 3
    cfg.max_decomposition_depth = 2

    async def _driver():
        orch = Orchestrator(cfg, poll_interval=0.02)
        orch.url = url
        orch.llm = _make_decomposer()
        async with EreborClient(url).connect() as c:
            await orch._tick(c)  # initial decompose -> 3 queued roots; none verified yet -> no expansion
            assert len(store.get_tasks()) == 3
            # Verify all roots so grounded expansion can proceed
            for root in store.get_tasks():
                store.transition(root.id, "running")
                store.set_result(root.id, "Verified root finding.")
                store.transition(root.id, "completed")
                store.transition(root.id, "verified")
            for _ in range(5):
                await orch._tick(c)

    asyncio.run(_driver())
    all_tasks = store.get_tasks()
    # grew beyond the 3 roots once tasks were verified, and never past the ceiling
    assert len(all_tasks) > 3
    assert len(all_tasks) <= 9
    # the DAG wired real dependencies (children depend on their batch siblings + parent)
    assert any(store.get_dependencies(t.id) for t in all_tasks)


def _make_decision(calls, result):
    def _decide() -> bool:
        calls["n"] += 1
        return result
    return _decide


def _make_completed(store, title="done"):
    t = store.add_task(title, "A completed research result with enough detail.", None, 0, "completed", "agent")
    store.set_result(t.id, "A real, sufficiently detailed result body for the task.")
    return t


def test_incomplete_verify_requeues_same_task_below_cap(server_env):
    port = server_env["port"]
    url = f"http://127.0.0.1:{port}/mcp"
    store = server_env["store"]
    t = _make_completed(store, title="Original incomplete task")

    async def _driver():
        orch = Orchestrator(EreborConfig(), poll_interval=0.05)  # max_requeues default 3
        orch.url = url
        orch._verify = _mk_verify("newtask", "missing the evidence section and a conclusion")
        async with EreborClient(url).connect() as c:
            await orch._tick(c)

    asyncio.run(_driver())
    # an INCOMPLETE verdict below the requeue cap requeues the SAME task; no follow-up yet
    queued = [x for x in store.get_tasks(["queued"])]
    assert len(queued) == 1
    assert queued[0].id == t.id
    orig = store.get_task(t.id)
    assert orig.state == "queued"
    assert orig.requeue_count == 1
    assert not orig.title.startswith("[incomplete]")
    # the judge's reason is carried in the clarified description for the next attempt
    assert "missing the evidence section and a conclusion" in orig.description
    # the reason is recorded as a requeued verdict, not a failure
    verdicts = store.get_verdicts(t.id)
    assert any(v["decision"] == "requeued" and "missing the evidence" in v["note"] for v in verdicts)


def test_incomplete_verdicts_requeue_then_fail_and_replace(server_env):
    port = server_env["port"]
    url = f"http://127.0.0.1:{port}/mcp"
    store = server_env["store"]
    orig = _make_completed(store, title="Original task")

    cfg = EreborConfig()
    cfg.max_requeues = 2  # -> requeue twice, then fail + replace on the 3rd verification failure

    async def _driver():
        orch = Orchestrator(cfg, poll_interval=0.05)
        orch.url = url
        orch._verify = _mk_verify("newtask", "still missing X")

        def _complete_again():
            store.set_result(orig.id, "partial attempt")
            store.transition(orig.id, "running", "tester")
            store.transition(orig.id, "completed", "agent")

        async with EreborClient(url).connect() as c:
            # failures 1 & 2 requeue the same task; failure 3 hits the cap (fail + replace)
            for _ in range(3):
                await orch._tick(c)
                if store.get_task(orig.id).state == "queued":
                    _complete_again()
            await orch._tick(c)

    asyncio.run(_driver())
    real_orig = store.get_task(orig.id)
    assert real_orig.state == "failed"          # replaced only after hitting the requeue cap
    assert real_orig.requeue_count == 2         # requeued exactly twice
    # a replacement task was created "in a different way" (rewrite/split), wired as its follow-up
    rewrites = [x for x in store.get_tasks(["queued"]) if x.followup_of == orig.id]
    assert rewrites, "expected a replacement task after the requeue cap"
    # two requeue verdicts, then a final failed verdict
    verdicts = store.get_verdicts(orig.id)
    assert sum(1 for v in verdicts if v["decision"] == "requeued") == 2
    assert any(v["decision"] == "failed" for v in verdicts)


def _arm_running(store, question="Q?"):
    from datetime import datetime, timezone

    rs = store.get_run()
    rs.status = "running"
    rs.question = question
    rs.started_at = datetime.now(timezone.utc).isoformat()
    store.set_run(rs)


def test_all_verified_publishes_once(server_env):
    port = server_env["port"]
    url = f"http://127.0.0.1:{port}/mcp"
    store = server_env["store"]
    t = store.add_task("T", "a desc", None, 0, "verified", "agent")
    store.set_result(t.id, "A real result body that is long enough to be a report.")
    _arm_running(store)

    calls = {"n": 0}

    async def _driver():
        orch = Orchestrator(EreborConfig(), poll_interval=0.05)
        orch.url = url
        orch._decide_complete = _make_decision(calls, True)
        async with EreborClient(url).connect() as c:
            await orch._tick(c)
            rs1 = store.get_run()
            await orch._tick(c)
            rs2 = store.get_run()
        return rs1, rs2

    rs1, rs2 = asyncio.run(_driver())
    assert calls["n"] == 1  # the completion judge is asked exactly once
    assert rs1.status == "answered"
    assert rs1.final_report
    assert rs2.status == "answered"


def test_run_completes_with_permanently_blocked_dependent(server_env):
    port = server_env["port"]
    url = f"http://127.0.0.1:{port}/mcp"
    store = server_env["store"]
    parent = store.add_task("Parent", "a desc", None, 0, "failed", "orchestrator")
    for _ in range(3):
        store.incr_requeue_count(parent.id)
    t = store.add_task("T", "a desc", None, 0, "verified", "agent")
    store.set_result(t.id, "A real result body that is long enough to be a report.")
    child = store.add_task("Child", "depends on parent", None, 0, "queued", "o")
    store.add_dependencies(child.id, [parent.id])
    _arm_running(store)

    calls = {"n": 0}

    async def _driver():
        orch = Orchestrator(EreborConfig(), poll_interval=0.05)
        orch.url = url
        orch._given_up.add(parent.id)
        orch._decide_complete = _make_decision(calls, True)
        async with EreborClient(url).connect() as c:
            await orch._tick(c)
            return store.get_run()

    rs = asyncio.run(_driver())
    assert rs.status == "answered"
    assert rs.final_report
    assert store.get_task(child.id).state == "queued"
    assert child.id not in {x.id for x in store.ready_queued()}


def test_all_verified_no_judge_waits_for_human_steering_and_expands(server_env):
    port = server_env["port"]
    url = f"http://127.0.0.1:{port}/mcp"
    store = server_env["store"]
    t = store.add_task("T", "a desc", None, 0, "verified", "agent")
    store.set_result(t.id, "A real result body that is long enough to be a report.")
    _arm_running(store)

    calls = {"n": 0}

    async def _driver():
        orch = Orchestrator(EreborConfig(), poll_interval=0.05)
        orch.url = url
        orch.question = "Q?"
        orch._decomposed_question = "Q?"  # steady-state run: decomposition already happened
        orch._decide_complete = _make_decision(calls, False)  # judge says "more work needed"
        async with EreborClient(url).connect() as c:
            await orch._tick(c)
            rs1 = store.get_run()
            await orch._tick(c)
            rs2 = store.get_run()
            # Human requests 2 more tasks via dashboard steering
            store.request_expansion(2)
            orch.llm = _make_decomposer()
            await orch._tick(c)
            rs3 = store.get_run()
        return rs1, rs2, rs3

    rs1, rs2, rs3 = asyncio.run(_driver())
    assert calls["n"] == 1  # only asked once per terminal phase
    assert rs1.status == "running" and rs1.final_report is None and rs1.awaiting_steering is True
    assert rs2.status == "running" and rs2.final_report is None and rs2.awaiting_steering is True  # does NOT auto-publish
    assert rs3.awaiting_steering is False
    assert rs3.expand_request == 0
    assert len(store.get_tasks()) == 3  # original + 2 newly generated tasks


def test_finalize_report_tool(server_env):
    port = server_env["port"]
    url = f"http://127.0.0.1:{port}/mcp"
    store = server_env["store"]
    t1 = store.add_task("Alpha", "desc1", None, 0, "verified", "agent")
    store.set_result(t1.id, "resultA body")
    t2 = store.add_task("Beta", "desc2", None, 0, "verified", "agent")
    store.set_result(t2.id, "resultB body")
    _arm_running(store)

    async def _driver():
        async with EreborClient(url).connect() as c:
            return _loads(await c.tool("finalize_report"))

    out = asyncio.run(_driver())
    assert out["ok"] is True
    assert out["status"] == "answered"
    assert out["tasks_verified"] == 2
    rr = store.get_run()
    assert rr.status == "answered" and rr.final_report
    assert "Alpha" in rr.final_report and "resultB body" in rr.final_report


def test_verify_records_reason_history(server_env):
    port = server_env["port"]
    url = f"http://127.0.0.1:{port}/mcp"
    store = server_env["store"]
    t = _make_completed(store)

    class _FakeLLM:
        def chat(self, messages):
            return "INCOMPLETE: missing citations to back the claim"

    async def _driver():
        orch = Orchestrator(EreborConfig(), poll_interval=0.05)
        orch.url = url
        orch.llm = _FakeLLM()
        async with EreborClient(url).connect() as c:
            await orch._tick(c)

    asyncio.run(_driver())
    verdicts = store.get_verdicts(t.id)
    # first INCOMPLETE verdict requeues the task (not failed), recording the judge's reason
    assert verdicts and verdicts[0]["decision"] == "requeued"
    assert "missing citations to back the claim" in verdicts[0]["note"]


def test_result_snippet_keeps_head_and_tail():
    orch = Orchestrator(EreborConfig())
    short = "short result"
    assert orch._result_snippet(short) == short
    # a long result keeps both its head and its closing tail (never just the head)
    big = "A" * 100 + "B" * 20000 + "END-OF-RESULT"
    shown = orch._result_snippet(big, limit=500)
    assert shown.startswith("AAA")
    assert shown.endswith("END-OF-RESULT")
    assert "[truncated" in shown


def test_parse_verdict_extracts_reason():
    orch = Orchestrator(EreborConfig())
    assert orch._parse_verdict("INCOMPLETE: missing citations") == ("newtask", "missing citations")
    assert orch._parse_verdict("INCOMPLETE: missing citations and a conclusion")[0] == "newtask"
    assert orch._parse_verdict("INCORRECT: wrong numbers") == ("requeue", "wrong numbers")
    assert orch._parse_verdict("VERIFIED: looks good") == ("verified", "looks good")
    # a bare verdict with no colon falls back to a generic reason
    assert orch._parse_verdict("VERIFIED") == ("verified", "ok")
    # <think> blocks and markdown formatting around the verdict token are handled cleanly
    assert orch._parse_verdict("<think>checking math...</think>\n**VERIFIED**: polarization is isotropic") == (
        "verified",
        "polarization is isotropic",
    )
    assert orch._parse_verdict("Reasoning line 1\nVerdict: INCOMPLETE: missing stdout") == (
        "newtask",
        "missing stdout",
    )


def test_verify_records_orchestrator_activity(server_env):
    port = server_env["port"]
    url = f"http://127.0.0.1:{port}/mcp"
    t = _make_completed(server_env["store"])

    async def _driver():
        orch = Orchestrator(EreborConfig(), poll_interval=0.05)
        orch.url = url
        async with EreborClient(url).connect() as c:
            await orch._tick(c)
        async with EreborClient(url).connect() as c:
            tasks = _loads(await c.resource("erebor://tasks")) or []
            detail = _loads(await c.tool("get_task_detail", task_id=t.id))
            return tasks, detail

    tasks, detail = asyncio.run(_driver())
    byid = {x["id"]: x for x in tasks}
    assert byid[t.id]["state"] == "verified"
    verify_entries = [a for a in detail["activity"] if a["stage"] == "verify"]
    assert any("verified by orchestrator" in a["message"] for a in verify_entries)


def test_verify_retries_on_transient_error(server_env):
    port = server_env["port"]
    url = f"http://127.0.0.1:{port}/mcp"
    store = server_env["store"]
    t = _make_completed(store)

    async def _driver():
        orch = Orchestrator(EreborConfig(), poll_interval=0.05)
        orch.url = url
        calls = {"n": 0}

        async def flaky_verify(task):
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("transient LLM failure")
            return ("verified", "ok")

        orch._verify = flaky_verify
        async with EreborClient(url).connect() as c:
            await orch._tick(c)  # first: raises -> not marked seen, stays completed
        first_state = store.get_task(t.id).state
        async with EreborClient(url).connect() as c:
            await orch._tick(c)  # second: succeeds -> verified
        second_state = store.get_task(t.id).state
        return first_state, second_state, calls["n"]

    first, second, calls = asyncio.run(_driver())
    assert first == "completed"
    assert second == "verified"
    assert calls == 2


def test_requeue_cap_marks_task_failed(server_env):
    port = server_env["port"]
    url = f"http://127.0.0.1:{port}/mcp"
    store = server_env["store"]
    orig = _make_completed(store, title="Requeue cap task")

    cfg = EreborConfig()
    cfg.max_requeues = 2

    def _recomplete(tid):
        store.claim_next("tester", ttl_seconds=30)
        store.set_result(tid, "A real, sufficiently detailed result body, again.")
        store.transition(tid, "completed", "agent")

    async def _driver():
        orch = Orchestrator(cfg, poll_interval=0.05)
        orch.url = url
        orch._verify = _mk_verify("requeue", "still incorrect")

        async with EreborClient(url).connect() as c:
            # 1st completion: count 0 < 2 -> requeued (count 1)
            await orch._tick(c)
            assert store.get_task(orig.id).requeue_count == 1
            # 2nd completion: count 1 < 2 -> requeued (count 2)
            _recomplete(orig.id)
            await orch._tick(c)
            assert store.get_task(orig.id).requeue_count == 2
            # 3rd completion: count 2 >= 2 -> give up (failed), no further requeue
            _recomplete(orig.id)
            await orch._tick(c)
            assert store.get_task(orig.id).requeue_count == 2

    asyncio.run(_driver())
    final = store.get_task(orig.id)
    assert final.state == "failed"
    # agents refuse to work on failed (terminal) items: it's never claimable
    assert orig.id not in {t.id for t in store.ready_queued()}
    verdicts = store.get_verdicts(orig.id)
    assert any(v["decision"] == "failed" and "gave up" in v["note"] for v in verdicts)


def test_failed_task_requeued_below_cap(server_env):
    port = server_env["port"]
    url = f"http://127.0.0.1:{port}/mcp"
    store = server_env["store"]
    t = store.add_task("Flaky", "desc", None, 0, "failed", "agent")

    cfg = EreborConfig()
    cfg.max_requeues = 2

    async def _driver():
        orch = Orchestrator(cfg, poll_interval=0.05)
        orch.url = url
        async with EreborClient(url).connect() as c:
            await orch._tick(c)

    asyncio.run(_driver())
    final = store.get_task(t.id)
    assert final.state == "queued"  # requeued (count 1, under the cap)
    assert final.requeue_count == 1
    assert t.id in {x.id for x in store.ready_queued()}


def test_failed_task_requeue_capped(server_env):
    port = server_env["port"]
    url = f"http://127.0.0.1:{port}/mcp"
    store = server_env["store"]
    t = store.add_task("Flaky", "desc", None, 0, "failed", "agent")
    store.incr_requeue_count(t.id)
    store.incr_requeue_count(t.id)  # already at the cap

    cfg = EreborConfig()
    cfg.max_requeues = 2

    async def _driver():
        orch = Orchestrator(cfg, poll_interval=0.05)
        orch.url = url
        async with EreborClient(url).connect() as c:
            await orch._tick(c)

    asyncio.run(_driver())
    final = store.get_task(t.id)
    assert final.state == "failed"  # at the cap, failed task is given up (terminal failed), not requeued
    assert t.id not in {x.id for x in store.ready_queued()}
    verdicts = store.get_verdicts(t.id)
    assert any(v["decision"] == "failed" and "gave up" in v["note"] for v in verdicts)


def test_requeue_cap_rewrites_and_splits(server_env):
    port = server_env["port"]
    url = f"http://127.0.0.1:{port}/mcp"
    store = server_env["store"]
    orig = _make_completed(store, title="Big scope task")
    dependent = store.add_task("Dependent", "uses output", None, 0, "queued", "o")
    store.add_dependencies(dependent.id, [orig.id])

    cfg = EreborConfig()
    cfg.max_requeues = 1

    def _recomplete(tid):
        store.claim_next("tester", ttl_seconds=30)
        store.set_result(tid, "A real, sufficiently detailed result body, again.")
        store.transition(tid, "completed", "agent")

    async def _driver():
        orch = Orchestrator(cfg, poll_interval=0.05)
        orch.url = url
        orch._verify = _mk_verify("requeue", "still incorrect")
        # simulate the LLM splitting the task into two sequential pieces
        orch._rewrite_task = lambda t, reasons: [
            ("Part A", "Produce part A.", "research", set()),
            ("Part B", "Produce part B.", "research", {1}),
        ]
        async with EreborClient(url).connect() as c:
            await orch._tick(c)  # requeue -> count 1 (== max)
            assert store.get_task(orig.id).requeue_count == 1
            _recomplete(orig.id)
            await orch._tick(c)  # give up + rewrite

    asyncio.run(_driver())
    assert store.get_task(orig.id).state == "failed"
    rewrites = [x for x in store.get_tasks(["queued"]) if x.followup_of == orig.id]
    assert len(rewrites) == 2
    assert all(r.title.startswith(f"{orig.id}.") for r in rewrites)
    a = next(r for r in rewrites if r.title.endswith("Part A"))
    b = next(r for r in rewrites if r.title.endswith("Part B"))
    # intra-batch dependency: Part B depends on Part A
    assert store.get_dependencies(b.id) == [a.id]
    # the dependent was re-wired onto the replacements and is no longer unsatisfiable
    assert set(store.get_dependencies(dependent.id)) == {a.id, b.id}
    assert not store.unsatisfiable(dependent.id)
    assert dependent.id not in {x.id for x in store.ready_queued()}  # waits for both to verify


def test_requeue_cap_giveup_no_llm_fallback(server_env):
    port = server_env["port"]
    url = f"http://127.0.0.1:{port}/mcp"
    store = server_env["store"]
    orig = _make_completed(store, title="Fallback task")

    cfg = EreborConfig()
    cfg.max_requeues = 1

    def _recomplete(tid):
        store.claim_next("tester", ttl_seconds=30)
        store.set_result(tid, "A real, sufficiently detailed result body, again.")
        store.transition(tid, "completed", "agent")

    async def _driver():
        orch = Orchestrator(cfg, poll_interval=0.05)
        orch.url = url
        orch._verify = _mk_verify("requeue", "still unclear")
        # no LLM configured -> _rewrite_task returns [] -> single fallback rewrite
        assert orch.llm is None
        async with EreborClient(url).connect() as c:
            await orch._tick(c)
            _recomplete(orig.id)
            await orch._tick(c)

    asyncio.run(_driver())
    assert store.get_task(orig.id).state == "failed"
    rewrites = [x for x in store.get_tasks(["queued"]) if x.followup_of == orig.id]
    assert len(rewrites) == 1
    assert "REPLACES failed task" in rewrites[0].description


def test_rewrite_bounded_by_followup_depth(server_env):
    port = server_env["port"]
    url = f"http://127.0.0.1:{port}/mcp"
    store = server_env["store"]
    parent = store.add_task("Parent", "d", None, 0, "queued", "o")
    orig = store.add_task("Orig", "d", None, 10, "completed", "agent", followup_of=parent.id)
    store.set_result(orig.id, "A real, sufficiently detailed result body.")

    cfg = EreborConfig()
    cfg.max_requeues = 1
    cfg.max_followup_depth = 1  # orig has followup_depth 1 -> at the cap, no rewrite

    def _recomplete(tid):
        store.claim_next("tester", ttl_seconds=30)
        store.set_result(tid, "A real, sufficiently detailed result body, again.")
        store.transition(tid, "completed", "agent")

    async def _driver():
        orch = Orchestrator(cfg, poll_interval=0.05)
        orch.url = url
        orch._verify = _mk_verify("requeue", "still incorrect")
        orch._rewrite_task = lambda t, reasons: [("R", "rewrite", "research", set())]
        async with EreborClient(url).connect() as c:
            await orch._tick(c)  # requeue -> count 1
            _recomplete(orig.id)
            await orch._tick(c)  # give up; rewrite skipped at depth cap

    asyncio.run(_driver())
    assert store.get_task(orig.id).state == "failed"
    assert not [x for x in store.get_tasks(["queued"]) if x.followup_of == orig.id]


def test_crash_loop_giveup_rewrites(server_env):
    port = server_env["port"]
    url = f"http://127.0.0.1:{port}/mcp"
    store = server_env["store"]
    t = store.add_task("Flaky", "desc", None, 0, "failed", "agent")
    store.incr_requeue_count(t.id)
    store.incr_requeue_count(t.id)  # at the cap

    cfg = EreborConfig()
    cfg.max_requeues = 2

    async def _driver():
        orch = Orchestrator(cfg, poll_interval=0.05)
        orch.url = url
        orch._rewrite_task = lambda task, reasons: [("Redo", "Redo it.", "research", set())]
        async with EreborClient(url).connect() as c:
            await orch._tick(c)

    asyncio.run(_driver())
    assert store.get_task(t.id).state == "failed"
    rewrites = [x for x in store.get_tasks(["queued"]) if x.followup_of == t.id]
    assert len(rewrites) == 1

def test_orchestrator_heartbeats_while_verifying(server_env):
    port = server_env["port"]
    url = f"http://127.0.0.1:{port}/mcp"
    store = server_env["store"]
    t = _make_completed(store, title="V")

    uid = "orch-test"
    store.register_agent("orchestrator", "orchestrator", pid=1, workdir="/tmp", hostname="h", uid=uid)

    async def _driver():
        orch = Orchestrator(EreborConfig(), poll_interval=0.05)
        orch.url = url
        orch.agent_uid = uid
        orch._verify = _mk_verify("verified", "ok")
        async with EreborClient(url).connect() as c:
            await orch._tick(c)

    asyncio.run(_driver())
    o = store.get_orchestrator()
    assert o is not None
    assert o["status_message"] == "verifying task #1"  # last action the orchestrator reported
    messages = [a["message"] for a in store.get_orchestrator_activity()]
    assert "verifying task #1" in messages


def test_incomplete_verify_fails_then_rewires_dependents(server_env):
    port = server_env["port"]
    url = f"http://127.0.0.1:{port}/mcp"
    store = server_env["store"]
    orig = _make_completed(store, title="Original incomplete task")
    dep = store.add_task("Dependent", "depends on orig", None, 0, "queued", "o")
    store.add_dependencies(dep.id, [orig.id])
    # a second dependent that also waits on another live parent (still re-wired)
    other = store.add_task("Other", "other parent", None, 0, "running", "a")
    dep2 = store.add_task("Dependent2", "depends on both", None, 0, "queued", "o")
    store.add_dependencies(dep2.id, [orig.id, other.id])

    cfg = EreborConfig()
    cfg.max_requeues = 2  # -> 3rd INCOMPLETE verdict fails the task and rewires its dependents

    async def _driver():
        orch = Orchestrator(cfg, poll_interval=0.05)
        orch.url = url
        orch._verify = _mk_verify("newtask", "missing the evidence section and a conclusion")
        async with EreborClient(url).connect() as c:
            for _ in range(3):
                await orch._tick(c)
                cur = store.get_task(orig.id)
                if cur and cur.state == "queued":
                    store.set_result(orig.id, "partial attempt")
                    store.transition(orig.id, "running", "tester")
                    store.transition(orig.id, "completed", "agent")
            await orch._tick(c)

    asyncio.run(_driver())
    assert store.get_task(orig.id).state == "failed"
    follow = next(x for x in store.get_tasks(["queued"]) if x.followup_of == orig.id)

    # dependents now point at the replacement (not the dead original) and are no longer
    # unsatisfiable; they wait for the replacement to be verified before running.
    assert store.get_dependencies(dep.id) == [follow.id]
    assert not store.unsatisfiable(dep.id)
    assert dep.id not in {x.id for x in store.ready_queued()}

    # dep2 keeps its other parent and gains the replacement
    assert set(store.get_dependencies(dep2.id)) == {other.id, follow.id}
    assert not store.unsatisfiable(dep2.id)


def test_followup_rewires_dependents_even_in_large_queue(server_env):
    """Regression: dependents must be re-wired even when they fall outside the top-500
    tasks returned by erebor://tasks. The re-wire uses a direct dependents lookup."""
    port = server_env["port"]
    url = f"http://127.0.0.1:{port}/mcp"
    store = server_env["store"]
    orig = _make_completed(store, title="Big orig")
    # seed a large queue so the dependent lands well past the top-500 slice
    for i in range(600):
        store.add_task(f"filler-{i}", f"filler {i}", None, 0, "queued", "o")
    dep = store.add_task("Dependent", "depends on orig", None, 0, "queued", "o")
    store.add_dependencies(dep.id, [orig.id])
    assert dep.id > 500

    cfg = EreborConfig()
    cfg.max_requeues = 2  # -> 3rd INCOMPLETE verdict fails the task and rewires dependents

    async def _driver():
        orch = Orchestrator(cfg, poll_interval=0.05)
        orch.url = url
        orch._verify = _mk_verify("newtask", "incomplete")
        async with EreborClient(url).connect() as c:
            for _ in range(3):
                await orch._tick(c)
                cur = store.get_task(orig.id)
                if cur and cur.state == "queued":
                    store.set_result(orig.id, "partial attempt")
                    store.transition(orig.id, "running", "tester")
                    store.transition(orig.id, "completed", "agent")
            await orch._tick(c)

    asyncio.run(_driver())
    assert store.get_task(orig.id).state == "failed"
    follow = next(x for x in store.get_tasks(["queued"]) if x.followup_of == orig.id)
    assert store.get_dependencies(dep.id) == [follow.id]
    assert not store.unsatisfiable(dep.id)


def test_verify_truncates_snippet():
    orch = Orchestrator(EreborConfig())
    captured = {}

    class FakeLLM:
        def chat(self, messages, **kwargs):
            captured["prompt"] = messages[1]["content"]
            return "VERIFIED: ok"

    async def _judge(fn):
        return fn()

    orch.llm = FakeLLM()  # type: ignore[assignment]
    orch._judge = _judge  # type: ignore[assignment]

    # small result is shown whole
    out = asyncio.run(orch._verify({"id": 1, "title": "T", "description": "d", "result": "x" * 1000}))
    assert out[0] == "verified"
    assert "RESULT:" in captured["prompt"]

    # long result is truncated well below the old 16k cap
    out2 = asyncio.run(orch._verify({"id": 2, "title": "T", "description": "d", "result": "y" * 20000}))
    assert out2[0] == "verified"
    assert len(captured["prompt"]) < 9000


def test_judge_enforces_deadline_returns_requeue():
    orch = Orchestrator(EreborConfig())
    stop = threading.Event()

    class FakeLLM:
        def chat(self, messages, **kwargs):
            stop.wait(timeout=10)  # blocks the worker until the test lets it go
            return "VERIFIED: ok"

    async def _short_judge(fn):
        return await asyncio.wait_for(asyncio.to_thread(fn), timeout=0.1)

    orch.llm = FakeLLM()  # type: ignore[assignment]
    real_judge = orch._judge
    orch._judge = _short_judge  # type: ignore[assignment]
    try:
        verdict, note = asyncio.run(orch._verify({"id": 3, "title": "T", "description": "d", "result": "a" * 200}))
    finally:
        orch._judge = real_judge
        stop.set()  # release the leaked worker thread so the process can exit
    assert verdict == "requeue"
    assert "timed out" in note


def test_judge_timeout_respects_orchestrator_llm_timeout(tmp_path):
    from erebor.config import load_orchestrator_config

    p = tmp_path / "orchestrator.toml"
    p.write_text('[llm]\ntimeout = 390\n')
    orch = Orchestrator(load_orchestrator_config(p))
    assert orch._judge_timeout() == 390.0

    p_small = tmp_path / "orchestrator_small.toml"
    p_small.write_text('[llm]\ntimeout = 45\n')
    orch_small = Orchestrator(load_orchestrator_config(p_small))
    assert orch_small._judge_timeout() == 45.0

    p_zero = tmp_path / "orchestrator_zero.toml"
    p_zero.write_text('[llm]\ntimeout = 0\n')
    orch_zero = Orchestrator(load_orchestrator_config(p_zero))
    assert orch_zero._judge_timeout() == 300.0

def test_decompose_prompt_types_strict_and_valid():
    from erebor.prompts.orchestrator import (
        AGENT_CAPABILITIES,
        APPROVE_SYSTEM,
        DECOMPOSE_SYSTEM,
        DIRECTOR_TYPES,
        EXPAND_SYSTEM,
        REWRITE_SYSTEM,
    )
    allowed = Orchestrator._ALLOWED_AGENT_TYPES
    # director may emit only a subset of the allowed types (never synthesis)
    for t in ["research", "code", "planner", "extraction", "reviewer", "editor"]:
        assert t in allowed
    assert "synthesis" not in DIRECTOR_TYPES
    for sys in (DECOMPOSE_SYSTEM, EXPAND_SYSTEM, REWRITE_SYSTEM):
        assert "depends_on: #k" in sys          # documented parseable format
        assert "machine-parsed" in sys.lower() or "parse" in sys.lower()
        assert AGENT_CAPABILITIES in sys
        assert "standard library" in sys
    assert AGENT_CAPABILITIES in APPROVE_SYSTEM
    # concrete sampled reply in the strict format survives the real parser, and noise lines drop
    reply = (
        "```\n"
        "research | Survey GNN methods | List GNN approaches for tabular data with sources. Success: annotated table. | depends_on: #0\n"
        "code | Baseline script | Write a runnable baseline classifier. Success: prints accuracy. | depends_on: #1\n"
        "reviewer | Check survey | Verify each cited result is real and labelled. Success: corrected list. | depends_on: #1\n"
        "some stray prose that is not a task\n"
        "```"
    )
    parsed = Orchestrator._parse_decomposition(reply)
    assert len(parsed) >= 3
    assert {p[2] for p in parsed} <= allowed
    titles = [p[0] for p in parsed]
    assert "Survey GNN methods" in titles and "Baseline script" in titles


def test_verify_prompt_contract_parses_exact_format():
    from erebor.prompts.orchestrator import AGENT_CAPABILITIES, VERIFY_SYSTEM
    assert "VERIFIED" in VERIFY_SYSTEM and "INCOMPLETE" in VERIFY_SYSTEM and "INCORRECT" in VERIFY_SYSTEM
    assert AGENT_CAPABILITIES in VERIFY_SYSTEM
    assert "Do NOT penalize an agent" in VERIFY_SYSTEM
    # the documented example line parses as newtask with the reason
    assert Orchestrator._parse_verdict("INCOMPLETE: the evidence section is missing") == (
        "newtask", "the evidence section is missing"
    )
    assert Orchestrator._parse_verdict("VERIFIED") == ("verified", "ok")
    assert Orchestrator._parse_verdict("INCORRECT: fabricated sources") == ("requeue", "fabricated sources")


def test_verify_includes_agent_type_and_clarified_distinguishes_verdicts():
    orch = Orchestrator(EreborConfig())
    captured = {}

    class _FakeLLM:
        def chat(self, messages, **_kw):
            captured["user"] = messages[1]["content"]
            return "VERIFIED: ok"

    orch.llm = _FakeLLM()  # type: ignore[assignment]
    task = {
        "id": 7,
        "title": "Run simulation",
        "description": "Compute Monte Carlo estimate.",
        "required_agent_type": "code",
        "requeue_count": 2,
        "result": "Simulation completed with stdlib random: mean=0.501.",
    }
    verdict, _note = asyncio.run(orch._verify(task))
    assert verdict == "verified"
    assert "AGENT TYPE: code (attempt #3)" in captured["user"]
    assert "GROUND-TRUTH PODMAN EXECUTION LOG:" in captured["user"]

    # When a real execution_log is attached, the verifier sees the verbatim container output
    task["execution_log"] = "exit_code: 0\nstdout:\nmean=0.501"
    verdict2, _note2 = asyncio.run(orch._verify(task))
    assert verdict2 == "verified"
    assert "exit_code: 0\nstdout:\nmean=0.501" in captured["user"]

    c_inc = orch._clarified(task, "missing confidence interval", verdict="newtask")
    assert "Previous attempt was incomplete: missing confidence interval" in c_inc
    assert "Build on your prior partial output" in c_inc

    # Re-clarifying replaces the previous [orchestrator note: ...] rather than stacking
    c_re = orch._clarified({"description": c_inc}, "wrong formula", verdict="requeue")
    assert c_re.count("[orchestrator note:") == 1
    assert "Previous attempt was rejected: wrong formula" in c_re
    assert "missing confidence interval" not in c_re


def test_tick_line_deduped_and_question_announced_once(server_env, capsys):
    port = server_env["port"]
    url = f"http://127.0.0.1:{port}/mcp"
    store = server_env["store"]
    # one active task -> decomposition is skipped (stable), no state churn between ticks
    task = store.add_task("T", "desc", None, 0, "queued", "o")

    async def _driver():
        orch = Orchestrator(EreborConfig(), poll_interval=0.05)
        orch.url = url
        async with EreborClient(url).connect() as c:
            await c.tool("start_run", question="Resolve the VHC")
            await orch._tick(c)
            await orch._tick(c)               # unchanged -> no second tick line
            store.transition(task.id, "running", "agent")
            await orch._tick(c)               # changed -> prints again

    capsys.readouterr()  # clear anything before the capture
    asyncio.run(_driver())
    err = capsys.readouterr().err
    tick_lines = [l for l in err.splitlines() if "tick:" in l]
    q_lines = [l for l in err.splitlines() if "research question:" in l]
    # deduped: unchanged tick prints once, state-change prints once; question prints once
    assert len(tick_lines) == 2, tick_lines
    assert len(q_lines) == 1, q_lines
    assert all("q=" not in l for l in tick_lines)


def test_externally_requeued_task_reverified_when_completed_again(server_env):
    port = server_env["port"]
    url = f"http://127.0.0.1:{port}/mcp"
    store = server_env["store"]
    t = _make_completed(store, title="ReverifyMe")

    async def _driver():
        orch = Orchestrator(EreborConfig(), poll_interval=0.05)
        orch.url = url
        orch._verify = _mk_verify("verified", "ok")
        async with EreborClient(url).connect() as c:
            await orch._tick(c)
            assert store.get_task(t.id).state == "verified"
            # Externally move back to queued -> running -> completed and tick between transitions
            store._conn.execute("UPDATE tasks SET state='queued' WHERE id=?", (t.id,))
            store._conn.commit()
            await orch._tick(c)  # prunes _seen_completed while task is not completed
            store.transition(t.id, "running", "agent")
            store.transition(t.id, "completed", "agent")
            await orch._tick(c)

    asyncio.run(_driver())
    assert store.get_task(t.id).state == "verified"


def test_incomplete_verdict_seeds_resume_context_while_incorrect_clears_it(server_env):
    port = server_env["port"]
    url = f"http://127.0.0.1:{port}/mcp"
    store = server_env["store"]
    t_inc = store.add_task("IncompleteTask", "desc", None, 0, "completed", "agent")
    store.set_result(t_inc.id, "Good partial work that should be preserved on INCOMPLETE.")
    t_bad = store.add_task("IncorrectTask", "desc", None, 0, "completed", "agent", resume_context="stale prior")
    store.set_result(t_bad.id, "Wrong output that should be discarded on INCORRECT.")

    async def _driver():
        orch = Orchestrator(EreborConfig(), poll_interval=0.05)
        orch.url = url

        async def _verify_by_id(task):
            if task["id"] == t_inc.id:
                return ("newtask", "add section 2")
            return ("requeue", "wrong approach")

        orch._verify = _verify_by_id
        async with EreborClient(url).connect() as c:
            await orch._tick(c)

    asyncio.run(_driver())
    inc_after = store.get_task(t_inc.id)
    bad_after = store.get_task(t_bad.id)
    assert inc_after.state == "queued" and inc_after.result == ""
    assert "Good partial work" in inc_after.resume_context
    assert bad_after.state == "queued" and bad_after.result == ""
    assert bad_after.resume_context == ""


def test_decide_complete_and_report_intro_receive_verified_findings(server_env):
    from erebor.prompts import DECIDE_COMPLETE_SYSTEM, REPORT_INTRO_SYSTEM

    port = server_env["port"]
    url = f"http://127.0.0.1:{port}/mcp"
    store = server_env["store"]
    t = store.add_task("Benchmark GNN vs XGBoost", "Compare accuracy.", None, 10, "verified", "agent")
    store.set_result(t.id, "XGBoost outperformed GNN on 14 of 15 tabular datasets.")
    _arm_running(store, question="Is GNN better than XGBoost on tabular data?")

    prompts: dict[str, str] = {}

    class _FakeLLM:
        def chat(self, messages, **_kw):
            sys_prompt = messages[0]["content"]
            user_prompt = messages[1]["content"]
            if sys_prompt == DECIDE_COMPLETE_SYSTEM:
                prompts["decide"] = user_prompt
                return "YES"
            if sys_prompt == REPORT_INTRO_SYSTEM:
                prompts["intro"] = user_prompt
                return "Executive synthesis: XGBoost wins on tabular benchmarks."
            return ""

    async def _driver():
        orch = Orchestrator(EreborConfig(), poll_interval=0.05)
        orch.url = url
        orch.llm = _FakeLLM()  # type: ignore[assignment]
        async with EreborClient(url).connect() as c:
            await orch._tick(c)

    asyncio.run(_driver())
    assert "decide" in prompts and "intro" in prompts
    assert "XGBoost outperformed GNN" in prompts["decide"]
    assert "XGBoost outperformed GNN" in prompts["intro"]
    rs = store.get_run()
    assert rs.status == "answered"
    assert "Executive synthesis: XGBoost wins" in (rs.final_report or "")


def test_expand_topic_includes_existing_plan_titles_and_prior_findings():
    orch = Orchestrator(EreborConfig())
    orch.question = "How do transformers scale?"
    captured = {}

    class _FakeLLM:
        def chat(self, messages, **_kw):
            captured["user"] = messages[1]["content"]
            return "research | Sub-topic 1 | Measure scaling laws. | depends_on: #0\n"

    orch.llm = _FakeLLM()  # type: ignore[assignment]
    topic = {
        "id": 1,
        "title": "Compute optimal scaling",
        "description": "Analyze Chinchilla scaling.",
        "result": "Found token-to-parameter ratio of 20:1.",
    }
    items = asyncio.run(orch._expand_topic(topic, 3, existing_titles=["Root task A", "Root task B"]))
    assert len(items) == 1
    assert "Found token-to-parameter ratio of 20:1." in captured["user"]
    assert "Root task A" in captured["user"] and "Root task B" in captured["user"]


def test_approve_rejects_exact_duplicate_and_passes_context():
    orch = Orchestrator(EreborConfig())
    orch.question = "Main question?"
    captured = {}

    class _FakeLLM:
        def chat(self, messages, **_kw):
            captured["user"] = messages[1]["content"]
            return "APPROVE"

    orch.llm = _FakeLLM()  # type: ignore[assignment]
    dup = {"title": "Survey GNN methods", "description": "A long enough description for vetting."}
    assert asyncio.run(orch._approve(dup, existing_titles=["Survey GNN methods"])) is False
    assert "user" not in captured  # rejected before calling LLM

    novel = {"title": "Novel benchmark", "description": "A long enough description for vetting."}
    ok = asyncio.run(
        orch._approve(
            novel,
            existing_titles=["Survey GNN methods"],
            prior_hits=[{"text": "Prior finding about GNNs"}],
        )
    )
    assert ok is True
    assert "Survey GNN methods" in captured["user"]
    assert "Prior finding about GNNs" in captured["user"]


def test_parse_decomposition_strips_trailing_pipe_and_create_batch_rewrites_refs(server_env):
    port = server_env["port"]
    url = f"http://127.0.0.1:{port}/mcp"
    store = server_env["store"]

    raw = (
        "research | Cattani-Deligne | Retrieve theorem. | depends_on: #0\n"
        "research | Voisin locus | Retrieve Voisin statement. | depends_on: #0\n"
        "extraction | Compare #1 and #2 | From tasks #1 and #2 (and #1-#2), build a table. | depends_on: #1,#2\n"
    )
    parsed = Orchestrator._parse_decomposition(raw)
    assert len(parsed) == 3
    assert all(not p[1].endswith("|") for p in parsed)

    # Seed 30 dummy tasks so the new batch gets IDs 31, 32, 33
    for i in range(30):
        store.add_task(f"Seed {i}", "seed", None, 0, "queued", "o")

    orch = Orchestrator(EreborConfig())
    orch.url = url

    async def _driver():
        async with EreborClient(url).connect() as c:
            await orch._create_batch(c, parsed, parent=3)

    asyncio.run(_driver())
    t33 = store.get_task(33)
    assert t33 is not None
    assert "From tasks #31 and #32 (and #31-#32), build a table." == t33.description
    assert set(store.get_dependencies(33)) == {3, 31, 32}


def test_parse_decomposition_infers_upstream_deps_for_extraction_and_ranges():
    raw = (
        "research | Task 1 | Gather sources A. | depends_on: #0\n"
        "research | Task 2 | Gather sources B. | depends_on: #0\n"
        "planner | Logic map | Combine #1-#2 into a map. | depends_on: #0\n"
        "extraction | Claim table | From parent outputs, extract a table. | depends_on: #0\n"
    )
    parsed = Orchestrator._parse_decomposition(raw)
    assert len(parsed) == 4
    assert parsed[0][3] == set()
    assert parsed[1][3] == set()
    # Planner task mentioning #1-#2 in description gets {1, 2}
    assert parsed[2][3] == {1, 2}
    # Extraction task with depends_on: #0 after upstream tasks auto-wires to {1, 2, 3}
    assert parsed[3][3] == {1, 2, 3}


def test_empty_judge_output_does_not_wipe_task_or_increment_requeue(server_env):
    port = server_env["port"]
    url = f"http://127.0.0.1:{port}/mcp"
    store = server_env["store"]
    t = _make_completed(store, title="Task 28 stand-in")
    orig_result = store.get_task(t.id).result

    calls = {"n": 0}

    class _FlakyJudgeLLM:
        def chat(self, messages, **_kw):
            calls["n"] += 1
            # First two attempts (tick 1) return empty string; tick 2 returns VERIFIED
            if calls["n"] <= 2:
                return ""
            return "VERIFIED: looks good"

    async def _driver():
        orch = Orchestrator(EreborConfig(), poll_interval=0.05)
        orch.url = url
        orch.llm = _FlakyJudgeLLM()  # type: ignore[assignment]
        async with EreborClient(url).connect() as c:
            await orch._tick(c)
            mid = store.get_task(t.id)
            assert mid.state == "completed"
            assert mid.requeue_count == 0
            assert mid.result == orig_result
            await orch._tick(c)
            final = store.get_task(t.id)
            assert final.state == "verified"
            assert final.requeue_count == 0

    asyncio.run(_driver())


def test_requeue_escalates_task_difficulty(server_env):
    port = server_env["port"]
    url = f"http://127.0.0.1:{port}/mcp"
    store = server_env["store"]
    t = store.add_task("Easy task", "do x", "research", 10, "queued", "orchestrator", difficulty="easy")
    store.transition(t.id, "running")
    store.set_result(t.id, "Wrong answer with enough characters to trigger LLM verification.")
    store.transition(t.id, "completed")

    async def _driver():
        orch = Orchestrator(EreborConfig(max_requeues=3), poll_interval=0.05)
        orch.url = url

        async def _fake_verify(task):
            return ("requeue", "needs fix")

        orch._verify = _fake_verify
        async with EreborClient(url).connect() as c:
            await orch._tick(c)
            t1 = store.get_task(t.id)
            assert t1.state == "queued"
            assert t1.difficulty == "medium"

            store.transition(t.id, "running")
            store.set_result(t.id, "Still wrong answer with enough characters to verify.")
            store.transition(t.id, "completed")
            await orch._tick(c)
            t2 = store.get_task(t.id)
            assert t2.state == "queued"
            assert t2.difficulty == "hard"

    asyncio.run(_driver())


def test_apply_difficulty_curve_preserves_llm_difficulties():
    cfg = EreborConfig(max_decomposition_tasks=100, difficulty_target={"easy": 55, "medium": 30, "hard": 15})
    orch = Orchestrator(cfg)
    mixed = [
        ("E1", "desc", "research", set(), "easy"),
        ("M1", "desc", "code", {1}, "medium"),
        ("H1", "desc", "planner", {1}, "hard"),
    ]
    wave1 = orch._apply_difficulty_curve(mixed, existing_tasks=[], is_initial=True)
    assert [x[4] for x in wave1] == ["easy", "medium", "hard"]

    existing_mid = [{"state": "queued", "difficulty": "easy"}] * 45
    wave_mid = orch._apply_difficulty_curve(mixed, existing_tasks=existing_mid, is_initial=False)
    assert [x[4] for x in wave_mid] == ["easy", "medium", "hard"]


def test_orchestrator_uses_kg_in_verify_and_expand():
    cfg = EreborConfig(max_decomposition_tasks=60)
    orch = Orchestrator(cfg)
    orch.question = "Test research question"
    seen_prompts: list[str] = []

    class FakeLLM:
        last_from_reasoning = False

        def chat(self, messages):
            seen_prompts.append(messages[-1]["content"])
            if "DESCRIPTION:" in messages[-1]["content"]:
                return "VERIFIED: matches canonical symbols"
            return "research | easy | Follow-up | Check gap | depends_on: #0"

    orch.llm = FakeLLM()  # type: ignore[assignment]
    kg_summary = "- [Symbol] w_i: calibration weight in [0, 1] [ASSUMES->Fixed Weights]"

    async def _go():
        v = await orch._verify(
            {"id": 1, "title": "Proof", "description": "prove bound", "result": "Detailed proof using w_i in [0,1]." * 3},
            kg_context=kg_summary,
        )
        assert v[0] == "verified"
        items = await orch._expand_topic(
            {"id": 1, "title": "Proof", "description": "prove bound", "result": "done"},
            per_call=3,
            kg_context=kg_summary,
        )
        assert len(items) == 1

    asyncio.run(_go())
    assert "CANONICAL KNOWLEDGE GRAPH" in seen_prompts[0]
    assert "calibration weight in [0, 1]" in seen_prompts[0]
    assert "Verified Knowledge Graph entities" in seen_prompts[1]
    assert "calibration weight in [0, 1]" in seen_prompts[1]


def test_orchestrator_early_stop_halts_expansion():
    import json

    cfg = EreborConfig(max_decomposition_tasks=60, allow_early_stop=True)
    orch = Orchestrator(cfg)
    orch.question = "Test question"

    class FakeLLM:
        last_from_reasoning = False

        def chat(self, messages):
            return "YES"

    orch.llm = FakeLLM()  # type: ignore[assignment]

    class FakeClient:
        async def tool(self, name, **kw):
            if name == "get_task_detail":
                tid = kw["task_id"]
                return json.dumps({"task": {"id": tid, "title": f"T{tid}", "result": f"Verified result {tid}"}})
            if name == "query_graph":
                return json.dumps({"nodes": [{"kind": "Theorem", "name": "Main Bound", "summary": "proved", "outgoing": []}]})
            return "{}"

    # 15 verified tasks out of 60 ceiling meets threshold -> early stop triggers
    verified_tasks = [{"id": i, "state": "verified", "title": f"T{i}"} for i in range(1, 16)]

    async def _go():
        stopped = await orch._maybe_early_stop(FakeClient(), verified_tasks, ceiling=60)
        assert stopped is True
        assert orch._expansion_stopped is True

        # Disabled when allow_early_stop=False
        orch.cfg.allow_early_stop = False
        orch._expansion_stopped = False
        orch._last_early_stop_verified = 0
        stopped2 = await orch._maybe_early_stop(FakeClient(), verified_tasks, ceiling=60)
        assert stopped2 is False
        assert orch._expansion_stopped is False

    asyncio.run(_go())


def test_orchestrator_early_stop_thoroughness_guards():
    import json
    from erebor.config import AgentType, OrchestratorConfig
    from erebor.prompts import DECIDE_COMPLETE_SYSTEM

    # Default config disables early-stop unless explicitly opted in
    assert EreborConfig().allow_early_stop is False
    assert OrchestratorConfig().allow_early_stop is False
    # Prompt enforces strict thoroughness rubric
    assert "Default to NO" in DECIDE_COMPLETE_SYSTEM
    assert "Unified apples-to-apples" in DECIDE_COMPLETE_SYSTEM
    assert "Audit & contradiction closure" in DECIDE_COMPLETE_SYSTEM

    captured_prompts: list[str] = []

    class FakeLLM:
        last_from_reasoning = False

        def chat(self, messages):
            captured_prompts.append(messages[1]["content"])
            return "YES"

    class FakeClient:
        async def tool(self, name, **kw):
            if name == "get_task_detail":
                tid = kw["task_id"]
                return json.dumps({"task": {"id": tid, "title": f"T{tid}", "result": f"Verified result {tid}"}})
            if name == "query_graph":
                return json.dumps({"nodes": []})
            if name == "get_kg_bridges":
                return json.dumps({
                    "contradiction_chains": [{"chain": "Claim A contradicts Claim B", "detail": "seed mismatch"}],
                    "theory_vs_empirical": {"theory_only_examples": ["Theorem X"]},
                })
            return "{}"

    async def _go():
        # 1. Scales threshold with large ceiling: ceiling=150 requires >= 37 verified, so 21 does NOT stop
        cfg = EreborConfig(max_decomposition_tasks=150, allow_early_stop=True)
        orch = Orchestrator(cfg)
        orch.question = "Compare Euclidean and Manhattan A*"
        orch.llm = FakeLLM()  # type: ignore[assignment]
        tasks_21 = [{"id": i, "state": "verified", "title": f"T{i}"} for i in range(1, 22)]
        assert await orch._maybe_early_stop(FakeClient(), tasks_21, ceiling=150) is False
        assert captured_prompts == []

        # 2. Blocks early-stop while any task is failed or completed (awaiting verification/retry)
        tasks_37 = [{"id": i, "state": "verified", "title": f"T{i}"} for i in range(1, 38)]
        assert await orch._maybe_early_stop(
            FakeClient(), tasks_37 + [{"id": 99, "state": "failed", "title": "Broken"}], ceiling=150
        ) is False
        assert await orch._maybe_early_stop(
            FakeClient(), tasks_37 + [{"id": 100, "state": "completed", "title": "Pending"}], ceiling=150
        ) is False
        assert captured_prompts == []

        # 3. Blocks early-stop when reviewer role is configured but no verified reviewer audit exists
        cfg_rev = OrchestratorConfig(
            max_decomposition_tasks=60,
            allow_early_stop=True,
            agent_types=[
                AgentType(id="coder", name="Coder", description="", system_prompt=""),
                AgentType(id="reviewer", name="Reviewer", description="", system_prompt=""),
            ],
        )
        orch_rev = Orchestrator(cfg_rev)
        orch_rev.question = "Compare Euclidean and Manhattan A*"
        orch_rev.llm = FakeLLM()  # type: ignore[assignment]
        tasks_15_no_rev = [
            {"id": i, "state": "verified", "title": f"T{i}", "required_agent_type": "coder"}
            for i in range(1, 16)
        ]
        assert await orch_rev._maybe_early_stop(FakeClient(), tasks_15_no_rev, ceiling=60) is False
        assert captured_prompts == []

        # Still blocks if reviewer task is queued/running even with one verified reviewer
        tasks_with_pending_rev = tasks_15_no_rev + [
            {"id": 16, "state": "verified", "title": "Audit 1", "required_agent_type": "reviewer"},
            {"id": 17, "state": "running", "title": "Audit 2", "required_agent_type": "reviewer"},
        ]
        assert await orch_rev._maybe_early_stop(FakeClient(), tasks_with_pending_rev, ceiling=60) is False
        assert captured_prompts == []

        # 4. Once reviewer audit is verified and no pending reviews/failures exist, passes KG gaps to judge
        tasks_ready = tasks_15_no_rev + [
            {"id": 16, "state": "verified", "title": "Audit 1", "required_agent_type": "reviewer"},
        ]
        assert await orch_rev._maybe_early_stop(FakeClient(), tasks_ready, ceiling=60) is True
        assert len(captured_prompts) == 1
        assert "Claim A contradicts Claim B" in captured_prompts[0]
        assert "Theorem X" in captured_prompts[0]
        assert "reviewer=1" in captured_prompts[0]

    asyncio.run(_go())


def test_role_mix_guidance_injected_in_decompose_and_expand():
    from erebor.prompts import EXPAND_SYSTEM

    assert "RESEARCH-FACTORY" in EXPAND_SYSTEM
    assert "`research`:" in EXPAND_SYSTEM

    cfg = EreborConfig(
        max_decomposition_tasks=100,
        agent_type_target={"research": 30, "planner": 25, "code": 20, "extraction": 10, "reviewer": 10, "editor": 5},
    )
    orch = Orchestrator(cfg)
    orch.question = "How do heuristic search algorithms behave on adversarial grids?"
    captured: list[str] = []

    class FakeLLM:
        last_from_reasoning = False

        def chat(self, messages):
            captured.append(messages[1]["content"])
            return "research | easy | T1 | Survey prior art. | depends_on: #0\n"

    orch.llm = FakeLLM()  # type: ignore[assignment]

    async def _go():
        await orch._decompose_question(orch.question)
        await orch._expand_topic(
            {"id": 1, "title": "Root", "description": "Desc", "result": "Findings"},
            per_call=4,
            existing_titles=["Root"],
            difficulty_counts={"easy": 10, "medium": 10, "hard": 0},
            role_counts={"code": 14, "planner": 5, "research": 1},
        )

    asyncio.run(_go())
    assert len(captured) == 2
    # Decompose prompt includes overall agent-type target
    assert "Overall agent-type target" in captured[0]
    assert "research=30%" in captured[0]
    # Expand prompt includes current counts and flags underrepresented roles with research first
    assert "Current agent-type mix (20 tasks)" in captured[1]
    assert "Underrepresented roles to prioritize" in captured[1]
    under_part = captured[1].split("Underrepresented roles to prioritize", 1)[1]
    assert "research" in under_part
    assert "extraction" in under_part
    assert "reviewer" in under_part
    # Overrepresented code (70% vs 20%) is NOT listed as underrepresented
    assert "code" not in under_part


def test_decompose_question_passes_max_decomposition_per_call_in_prompt():
    from erebor.prompts import DECOMPOSE_SYSTEM, EXPAND_SYSTEM

    assert "up to 15" not in DECOMPOSE_SYSTEM
    assert "up to 10" not in EXPAND_SYSTEM

    cfg = EreborConfig(max_decomposition_tasks=200, max_decomposition_per_call=150)
    orch = Orchestrator(cfg)
    captured = {}

    class FakeLLM:
        last_from_reasoning = False

        def chat(self, messages):
            captured["user"] = messages[1]["content"]
            return "research | easy | T1 | Desc 1 | depends_on: #0\n"

    orch.llm = FakeLLM()  # type: ignore[assignment]
    out = asyncio.run(orch._decompose_question("Big open problem?"))
    assert len(out) == 1
    assert "up to 150 atomic sub-tasks" in captured["user"]


def test_paused_run_verifies_completed_but_skips_vetting_and_expansion(server_env):
    port = server_env["port"]
    url = f"http://127.0.0.1:{port}/mcp"
    store = server_env["store"]

    _arm_running(store, question="What is the bound?")
    t_comp = store.add_task("Completed task", "Check bound.", "research", 5, "completed", "agent")
    store.set_result(t_comp.id, "Proved the bound is <= 2 with full derivation.")
    t_prop = store.add_task("Proposed task", "Extra work.", "research", 1, "proposed", "dashboard")
    store.pause_run()

    class _FakeLLM:
        def chat(self, messages, **_kw):
            return "VERIFIED: solid derivation"

    async def _driver():
        orch = Orchestrator(EreborConfig(), poll_interval=0.05)
        orch.url = url
        orch.llm = _FakeLLM()  # type: ignore[assignment]
        async with EreborClient(url).connect() as c:
            await orch._tick(c)
        assert orch._paused is True

    asyncio.run(_driver())
    assert store.get_task(t_comp.id).state == "verified"
    # Proposed task should remain unvetted while paused
    assert store.get_task(t_prop.id).state == "proposed"
    # Run remains paused (no completion/answered transition)
    assert store.get_run().status == "paused"


def test_parse_decomposition_promotes_execution_tasks_to_code():
    raw = (
        "research | easy | Survey NexCP | Summarize Barber 2023 theorems and standard grid benchmarks (Dragon Age, mazes). | depends_on: #0\n"
        "research | medium | Validate Split CP | Write split_cp.py and run unit-test simulation on 5000 draws. | depends_on: #1\n"
        "planner | hard | Prove bound | Derive bound and check edge case with SymPy. | depends_on: #1\n"
        "editor | easy | Synthesize final report | Assemble benchmark tables and theorem summary into final report. | depends_on: #2\n"
    )
    parsed = Orchestrator._parse_decomposition(raw)
    assert len(parsed) == 4
    assert parsed[0][2] == "research"  # lit survey mentioning 'grid benchmarks' stays research
    assert parsed[1][2] == "code"      # script + unit-test simulation promoted to code
    assert parsed[2][2] == "planner"   # planner already has execute, stays planner
    assert parsed[3][2] == "editor"    # synthesis/editor mentioning 'benchmark tables' stays editor


def test_tick_reclaims_expired_leases_even_when_paused(server_env):
    port = server_env["port"]
    url = f"http://127.0.0.1:{port}/mcp"
    store = server_env["store"]

    _arm_running(store, question="Test expired lease reclaim?")
    t = store.add_task("Stuck task", "Desc", "research", 5, "queued", "o")
    # Claim with an already-expired lease (-10s)
    store.claim_next("dead-worker", ttl_seconds=-10.0)
    assert store.get_task(t.id).state == "running"
    store.pause_run()

    async def _driver():
        orch = Orchestrator(EreborConfig(), poll_interval=0.05)
        orch.url = url
        async with EreborClient(url).connect() as c:
            await orch._tick(c)

    asyncio.run(_driver())
    assert store.get_task(t.id).state == "queued"
    assert store.get_run().status == "paused"


def test_orchestrator_fails_fast_when_llm_missing_or_unreachable(tmp_path):
    from erebor.config import LLMConfig, OrchestratorConfig

    # 1. Missing / blank api_key -> run_forever fails immediately before connecting
    ocfg_empty = OrchestratorConfig(config_dir=str(tmp_path), llm=LLMConfig(api_key="   "))
    orch_empty = Orchestrator(ocfg_empty)
    with pytest.raises(RuntimeError, match="no \\[llm\\] api_key configured"):
        asyncio.run(orch_empty.run_forever())

    # 2. Configured api_key, but LLM endpoint fails ping -> fails immediately
    ocfg_live = OrchestratorConfig(
        config_dir=str(tmp_path),
        llm=LLMConfig(api_key="sk-test", base_url="http://127.0.0.1:9999/v1", model="test-model"),
    )
    orch_fail = Orchestrator(ocfg_live)

    def _boom(timeout=8.0):
        raise ConnectionError("connection refused")

    orch_fail.llm.ping = _boom  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="cannot talk to LLM"):
        asyncio.run(orch_fail.run_forever())

    # 3. Reachable LLM passes _verify_llm_or_raise
    orch_ok = Orchestrator(ocfg_live)
    orch_ok.llm.ping = lambda timeout=8.0: None  # type: ignore[method-assign]
    orch_ok._verify_llm_or_raise()


def test_background_verifier_runs_staggered_tasks_in_parallel_without_blocking_tick(server_env):
    """Completed tasks arriving on different ticks verify concurrently without blocking the tick loop,
    and faster tasks are marked verified immediately without waiting for slower in-flight tasks."""
    url = f"http://127.0.0.1:{server_env['port']}/mcp"
    store = server_env["store"]
    _arm_running(store, question="How does X work?")
    t1 = store.add_task("Slow verify task", "Detailed derivation 1", "research", 10, "queued", "o")
    t2 = store.add_task("Fast verify task", "Detailed derivation 2", "research", 10, "queued", "o")
    # Only t1 is completed on tick 1
    store.claim_next("a1")
    store.submit_result(t1.id, "Detailed result for task 1 " * 10)

    orch = Orchestrator(EreborConfig(), max_concurrent_judgements=4)
    orch.url = url
    orch._decomposed_question = "How does X work?"

    async def _go():
        gate_t1 = asyncio.Event()
        started_t1 = asyncio.Event()
        active = 0
        max_active = 0
        calls_per_task: dict[int, int] = {}

        async def _verify(task, kg_ctx=""):
            nonlocal active, max_active
            tid = task["id"]
            calls_per_task[tid] = calls_per_task.get(tid, 0) + 1
            active += 1
            max_active = max(max_active, active)
            try:
                if tid == t1.id:
                    started_t1.set()
                    await gate_t1.wait()
                return ("verified", f"ok #{tid}")
            finally:
                active -= 1

        orch._verify = _verify  # type: ignore[method-assign]

        async with EreborClient(url).connect() as c:
            # Tick 1: spawns t1 verification in background and returns immediately without blocking
            await orch._tick(c, background_verify=True)
            await asyncio.wait_for(started_t1.wait(), timeout=2.0)
            assert t1.id in orch._in_flight_verifications

            # While t1 is still verifying, t2 completes and tick 2 starts verifying t2 in parallel
            store.claim_next("a2")
            store.submit_result(t2.id, "Detailed result for task 2 " * 10)
            await orch._tick(c, background_verify=True)

            # Wait briefly for fast t2 to finish while slow t1 is still blocked on gate_t1
            for _ in range(50):
                if store.get_task(t2.id).state == "verified":
                    break
                await asyncio.sleep(0.02)

            assert store.get_task(t2.id).state == "verified"
            assert store.get_task(t1.id).state == "completed"  # t1 is still verifying
            assert max_active == 2  # both verified concurrently
            assert calls_per_task[t1.id] == 1  # tick 2 did NOT duplicate t1 verification

            # Release t1 and wait for it to finish
            gate_t1.set()
            for _ in range(50):
                if store.get_task(t1.id).state == "verified" and not orch._in_flight_verifications:
                    break
                await asyncio.sleep(0.02)
            assert store.get_task(t1.id).state == "verified"
            assert not orch._in_flight_verifications

    asyncio.run(_go())


def test_orchestrator_handles_human_direction_and_qa_messages(server_env):
    url = f"http://127.0.0.1:{server_env['port']}/mcp"
    store = server_env["store"]
    _arm_running(store, question="How do we optimize A*?")
    store.add_task("Existing verified baseline", "desc", "research", 10, "verified", "o")
    store.set_steering_direction("Focus on JPS comparison")
    m_q = store.add_orchestrator_message("How many tasks are verified?", kind="question")
    m_d = store.add_orchestrator_message("Add a JPS benchmark task", kind="direction")

    orch = Orchestrator(EreborConfig())
    orch.url = url
    orch._decomposed_question = "How do we optimize A*?"

    seen_prompts: list[str] = []

    class FakeLLM:
        last_from_reasoning = False

        def chat(self, messages, **_kw):
            user_text = messages[-1]["content"]
            seen_prompts.append(user_text)
            if "NEW HUMAN DIRECTION:" in user_text:
                return (
                    "Creating a benchmark task against JPS.\n"
                    "NEW_TASKS:\n"
                    "code | medium | Benchmark JPS vs A* | Run JPS and A* on 64x64 grids. | depends_on: none\n"
                )
            return "Currently 1 task is verified (Existing verified baseline)."

    orch.llm = FakeLLM()  # type: ignore[assignment]

    async def _go():
        async with EreborClient(url).connect() as c:
            await orch._tick(c)

    asyncio.run(_go())

    # Active steering direction was synced from erebor://run
    assert orch._steering_direction == "Focus on JPS comparison"
    assert any("Focus on JPS comparison" in p for p in seen_prompts)

    # Both messages answered; direction message created a queued task
    by_id = {m["id"]: m for m in store.get_orchestrator_messages()}
    assert by_id[m_q["id"]]["status"] == "answered"
    assert "1 task is verified" in by_id[m_q["id"]]["response"]
    assert by_id[m_q["id"]]["tasks_created"] == []

    assert by_id[m_d["id"]]["status"] == "answered"
    assert len(by_id[m_d["id"]]["tasks_created"]) == 1
    new_tid = by_id[m_d["id"]]["tasks_created"][0]
    new_task = store.get_task(new_tid)
    assert new_task.title == "Benchmark JPS vs A*"
    assert new_task.state == "queued"


def test_orchestrator_periodic_cross_pollination_spawns_from_kg_bridges(server_env):
    url = f"http://127.0.0.1:{server_env['port']}/mcp"
    store = server_env["store"]
    _arm_running(store, question="Unify adversarial A* waste bounds")
    t1 = store.add_task("Branch A bound", "d", "research", 10, "verified", "o")
    store.set_result(t1.id, "Proved W(N) <= N/2.")
    t2 = store.add_task("Branch B benchmark", "d", "code", 10, "verified", "o")
    store.set_result(t2.id, "Benchmarked decoy W(N).")
    store.ingest_kg_payload(
        t1.id,
        {
            "nodes": [
                {"name": "W(N)", "kind": "Symbol", "summary": "Waste ratio"},
                {"name": "ThmA", "kind": "Theorem", "summary": "Ceiling"},
            ],
            "edges": [{"src": "ThmA", "src_kind": "Theorem", "relation": "USES_SYMBOL", "dst": "W(N)", "dst_kind": "Symbol"}],
        },
    )
    store.ingest_kg_payload(
        t2.id,
        {
            "nodes": [{"name": "DecoyBench", "kind": "Experiment", "summary": "Decoy benchmark"}],
            "edges": [{"src": "DecoyBench", "src_kind": "Experiment", "relation": "USES_SYMBOL", "dst": "W(N)", "dst_kind": "Symbol"}],
        },
    )

    cfg = EreborConfig(max_decomposition_tasks=20)
    orch = Orchestrator(cfg)
    orch.url = url
    orch.question = "Unify adversarial A* waste bounds"
    orch._cross_pollination_interval = 2

    seen_prompts: list[str] = []

    class FakeCrossLLM:
        last_from_reasoning = False

        def chat(self, messages, **_kw):
            seen_prompts.append(messages[-1]["content"])
            return (
                "code | hard | Cross-branch W(N) empirical tightness test | "
                "Test whether DecoyBench achieves ThmA's W(N) ceiling at N=64,128. | depends_on: none"
            )

    orch.llm = FakeCrossLLM()  # type: ignore[assignment]

    async def _go():
        async with EreborClient(url).connect() as c:
            tasks = [
                {"id": t1.id, "title": t1.title, "state": "verified"},
                {"id": t2.id, "title": t2.title, "state": "verified"},
            ]
            c1 = await orch._maybe_cross_pollinate(c, {"status": "running"}, tasks)
            # Second call at same verified count must not double-fire
            c2 = await orch._maybe_cross_pollinate(c, {"status": "running"}, tasks)
            return c1, c2

    created1, created2 = asyncio.run(_go())
    assert len(created1) == 1
    assert created2 == []
    assert seen_prompts and "Symbol:W(N)" in seen_prompts[0]
    new_t = store.get_task(created1[0])
    assert new_t is not None
    assert "Cross-branch W(N)" in new_t.title
    assert new_t.state == "queued"


def test_orchestrator_direction_requested_count_bypasses_max_decomposition_tasks(server_env):
    url = f"http://127.0.0.1:{server_env['port']}/mcp"
    store = server_env["store"]
    _arm_running(store, question="Stress-test A* at large N")
    # Already exceed max_decomposition_tasks=2 before the human direction arrives
    for i in range(1, 4):
        t = store.add_task(f"Pre-existing {i}", "d", "research", 10, "verified", "o")
        store.set_result(t.id, f"Done {i}.")
    m = store.add_orchestrator_message(
        "Create 8 large-N benchmark tasks",
        kind="direction",
        requested_count=8,
    )

    cfg = EreborConfig(max_decomposition_tasks=2)
    orch = Orchestrator(cfg)
    orch.url = url
    orch._decomposed_question = "Stress-test A* at large N"

    call_n = 0

    class BatchDirectionLLM:
        last_from_reasoning = False

        def chat(self, messages, **_kw):
            nonlocal call_n
            call_n += 1
            if call_n == 1:
                lines = [
                    f"code | medium | Large-N Bench {i} | Run benchmark {i}. | depends_on: none"
                    for i in range(1, 6)
                ]
                return "Starting large-N benchmarks.\nNEW_TASKS:\n" + "\n".join(lines)
            lines = [
                f"code | medium | Large-N Bench {i} | Run benchmark {i}. | depends_on: none"
                for i in range(6, 9)
            ]
            return "NEW_TASKS:\n" + "\n".join(lines)

    orch.llm = BatchDirectionLLM()  # type: ignore[assignment]

    async def _go():
        async with EreborClient(url).connect() as c:
            await orch._tick(c)

    asyncio.run(_go())

    by_id = {x["id"]: x for x in store.get_orchestrator_messages()}
    ans = by_id[m["id"]]
    assert ans["status"] == "answered"
    assert len(ans["tasks_created"]) == 8
    assert len(store.get_tasks(["queued"])) == 8


def test_concurrent_giveup_and_handle_failed_does_not_duplicate_rewrites(server_env):
    port = server_env["port"]
    url = f"http://127.0.0.1:{port}/mcp"
    store = server_env["store"]
    _arm_running(store)

    t = store.add_task("Hard proof", "Prove theorem", "planner", 10, "queued", "orchestrator")
    store.transition(t.id, "running")
    store.set_result(t.id, "Broken proof")
    store.transition(t.id, "completed")
    # Simulate 3 prior requeues so next rejection gives up and rewrites
    with store._lock, store._conn:
        store._conn.execute("UPDATE tasks SET requeue_count=3 WHERE id=?", (t.id,))

    cfg = EreborConfig()
    cfg.max_requeues = 3
    orch = Orchestrator(cfg)
    orch.url = url
    orch._decomposed_question = "Q?"

    rewrite_calls = 0

    async def slow_rewrite(task_dict, reasons):
        nonlocal rewrite_calls
        rewrite_calls += 1
        await asyncio.sleep(0.15)
        return [
            ("Subtask 1", "Do part 1", "planner", set(), "hard"),
            ("Subtask 2", "Do part 2", "code", {1}, "hard"),
        ]

    orch._rewrite_task = slow_rewrite  # type: ignore[method-assign]

    async def _go():
        async with EreborClient(url).connect() as c:
            tasks = _loads(await c.resource("erebor://tasks")) or []
            td = next(x for x in tasks if x["id"] == t.id)
            # Launch give-up in background, then immediately run _handle_failed_tasks while rewrite is mid-flight
            bg = asyncio.create_task(orch._apply_verification_verdict(c, td, "incorrect", "still invalid"))
            await asyncio.sleep(0.05)
            tasks_now = _loads(await c.resource("erebor://tasks")) or []
            await orch._handle_failed_tasks(c, tasks_now)
            await bg

    asyncio.run(_go())
    assert rewrite_calls == 1
    children = [x for x in store.get_tasks() if x.followup_of == t.id]
    assert len(children) == 2


def test_orchestrator_uses_dedicated_verifier_llm():
    from erebor.config import LLMConfig, OrchestratorConfig

    cfg = OrchestratorConfig(
        llm=LLMConfig(api_key="sk-main", base_url="http://llm.test/v1", model="main-model", timeout=120),
        verifier_llm=LLMConfig(api_key="sk-main", base_url="http://llm.test/v1", model="verifier-model", timeout=420),
        planner_llm=LLMConfig(api_key="sk-plan", base_url="http://plan.test/v1", model="planner-model", timeout=480),
    )
    orch = Orchestrator(cfg)
    assert orch.llm is not None
    assert orch.verifier_llm is not None
    assert orch.planner_llm is not None
    assert orch.verifier_llm is not orch.llm
    assert orch.planner_llm is not orch.llm
    assert orch._verifier_llm_cfg().model == "verifier-model"
    assert orch._planner_llm_cfg().model == "planner-model"
    assert orch._judge_timeout(orch._verifier_llm_cfg()) == 420.0
    assert orch._judge_timeout(orch._planner_llm_cfg()) == 480.0

    calls: list[str] = []

    class FakeClient:
        last_from_reasoning = False

        def __init__(self, tag: str, reply: str) -> None:
            self.tag = tag
            self.reply = reply
            self.pinged = 0

        def has_live_api_key(self) -> bool:
            return True

        def ping(self, timeout: float = 10.0) -> None:
            self.pinged += 1

        def chat(self, messages, **_kw) -> str:
            calls.append(self.tag)
            return self.reply

    main_fake = FakeClient("main", "APPROVE")
    ver_fake = FakeClient("verifier", "VERIFIED: looks solid")
    plan_fake = FakeClient(
        "planner",
        "research | easy | Survey A* bounds | Gather prior-art adversarial grid bounds. | depends_on: none",
    )
    orch.llm = main_fake  # type: ignore[assignment]
    orch.verifier_llm = ver_fake  # type: ignore[assignment]
    orch.planner_llm = plan_fake  # type: ignore[assignment]

    # Startup check pings main LLM, verifier LLM, and planner LLM
    orch._verify_llm_or_raise()
    assert main_fake.pinged == 1
    assert ver_fake.pinged == 1
    assert plan_fake.pinged == 1

    # _verify uses verifier_llm; _approve uses main llm; planning methods use planner_llm
    verdict, reason = asyncio.run(
        orch._verify({"title": "T", "description": "D", "result": "Detailed verified result exceeding 20 chars."})
    )
    assert verdict == "verified"
    assert "looks solid" in reason
    approved = asyncio.run(
        orch._approve(
            {
                "title": "Survey adversarial A* grid constructions",
                "description": "Compare prior-art adversarial grid benchmarks for A* with Manhattan heuristic.",
                "required_agent_type": "research",
            }
        )
    )
    assert approved is True
    decomposed = asyncio.run(orch._decompose_question("Find worst-case A* grids"))
    assert len(decomposed) == 1
    plan_fake.reply = "YES"
    assert asyncio.run(orch._decide_complete("All findings verified.")) is True
    assert calls == ["verifier", "main", "planner", "planner"]


def test_expand_work_respects_backlog_gate_and_expansion_cap(server_env):
    port = server_env["port"]
    url = f"http://127.0.0.1:{port}/mcp"
    store = server_env["store"]
    _arm_running(store)

    # 1 verified task + 3 already-queued tasks (at max_queued_tasks=3)
    v = store.add_task("Verified root", "desc", "research", 10, "verified", "orchestrator")
    q1 = store.add_task("Queued 1", "desc", "code", 5, "queued", "orchestrator")
    q2 = store.add_task("Queued 2", "desc", "code", 5, "queued", "orchestrator")
    q3 = store.add_task("Queued 3", "desc", "code", 5, "queued", "orchestrator")

    cfg = EreborConfig(
        max_decomposition_tasks=50,
        max_decomposition_per_call=15,
        max_expansion_per_call=2,
        max_queued_tasks=3,
    )
    orch = Orchestrator(cfg)
    orch.url = url
    orch._decomposed_question = "Q?"

    seen_per_call: list[int] = []

    async def fake_expand(topic, per_call, existing_titles=None, diff_counts=None, kg_ctx=""):
        seen_per_call.append(per_call)
        return [(f"Child {i}", f"Do child {i}", "code", set(), "easy") for i in range(1, per_call + 3)]

    orch._expand_topic = fake_expand  # type: ignore[method-assign]

    async def _go():
        async with EreborClient(url).connect() as c:
            # 1) Queued == 3 >= max_queued_tasks (3): automatic expansion is paused
            await orch._expand_work(c, run={"status": "running", "expand_request": 0})
            assert seen_per_call == []

            # 2) Drain one queued task -> queued == 2 < 3: expansion runs capped at max_expansion_per_call=2
            store.transition(q1.id, "running")
            await orch._expand_work(c, run={"status": "running", "expand_request": 0})
            assert seen_per_call == [2]

            # 3) Human expand_request bypasses backlog gate even when queued >= 3
            assert len(store.get_tasks(["queued"])) >= 3
            store.add_task("Verified 2", "desc", "research", 10, "verified", "orchestrator")
            await orch._expand_work(c, run={"status": "running", "expand_request": 4})
            assert seen_per_call == [2, 4]

    asyncio.run(_go())
    assert store.get_task(v.id).children_generated == 1


def test_load_orchestrator_config_parses_backlog_and_expansion_caps(tmp_path):
    from erebor.config import load_orchestrator_config

    p = tmp_path / "orchestrator.toml"
    p.write_text(
        "max_decomposition_tasks = 150\n"
        "max_decomposition_per_call = 15\n"
        "max_expansion_per_call = 4\n"
        "max_queued_tasks = 18\n",
        encoding="utf-8",
    )
    cfg = load_orchestrator_config(p)
    assert cfg.max_decomposition_per_call == 15
    assert cfg.max_expansion_per_call == 4
    assert cfg.max_queued_tasks == 18


def test_parse_decomposition_handles_swapped_difficulty_and_type():
    from erebor.decomposition import parse_decomposition

    raw = (
        "medium | planner | Expansion-set characterization lemma | Prove or falsify the lemma. | depends_on: #3\n"
        "easy | reviewer | Audit metric loopholes | Audit the spec and proof. | depends_on: #3\n"
    )
    parsed = parse_decomposition(raw)
    assert len(parsed) == 2
    assert parsed[0] == ("Expansion-set characterization lemma", "Prove or falsify the lemma.", "planner", {3}, "medium")
    assert parsed[1] == ("Audit metric loopholes", "Audit the spec and proof.", "reviewer", {3}, "easy")

















