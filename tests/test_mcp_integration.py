from __future__ import annotations

import asyncio
import socket
import threading
import time

import pytest

from erebor.client import EreborClient, UsageReporter, _loads
from erebor.llm import Budget
from erebor.logging import AuditLog
from erebor.mcp_server import EreborServer
from erebor.store.db import TaskStore
from erebor.store.vectors import VectorStore


class FakeEmbed:
    def embed_query(self, text: str) -> list[float]:
        return [float(len(text))]


def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


@pytest.fixture()
def erebor_env(tmp_path):
    audit = AuditLog(tmp_path / "audit.jsonl")
    store = TaskStore(tmp_path / "t.db", audit=audit)
    vectors = VectorStore(tmp_path / "vs", embedder=FakeEmbed())
    budget = Budget()

    def _persist(inp, out, cost, model=""):
        store.bump_counter("tokens_in", inp)
        store.bump_counter("tokens_out", out)
        store.bump_counter("cost", cost)
        if model:
            store.bump_counter(f"tokens_in.{model}", inp)
            store.bump_counter(f"tokens_out.{model}", out)
            store.bump_counter(f"cost.{model}", cost)

    budget.on_record = _persist
    server = EreborServer(store, vectors, budget, artefacts_path=str(tmp_path / "art"))
    port = _free_port()

    def _serve():
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        loop.run_until_complete(
            server.server.run_streamable_http_async(
                host="127.0.0.1", port=port, streamable_http_path="/mcp", stateless_http=True
            )
        )

    t = threading.Thread(target=_serve, daemon=True)
    t.start()
    for _ in range(50):
        try:
            asyncio.run(connect_and_ping(port))
            break
        except Exception:
            time.sleep(0.1)
    yield {"port": port, "store": store}


async def connect_and_ping(port: int):
    async with EreborClient(f"http://127.0.0.1:{port}/mcp").connect():
        pass


async def _full_flow(port: int):
    url = f"http://127.0.0.1:{port}/mcp"
    async with EreborClient(url).connect() as c:
        # propose
        proposed = _loads(await c.tool("propose_task", title="T1", description="Research causal ML methods.", required_agent_type="research", priority=5))
        tid = proposed["task"]["id"]

        # orchestrator approves
        await c.tool("approve_task", task_id=tid)

        # agent claims
        claimed = _loads(await c.tool("claim_task"))
        assert claimed["claimed"] is True
        assert claimed["task"]["id"] == tid
        assert claimed["task"]["state"] == "running"

        # submit (not embedded in ChromaDB yet while awaiting verification)
        await c.tool("submit_result", task_id=tid, result="A genuine completed research result with enough detail.")
        hits_before = _loads(await c.tool("search_context", query="causal ML", k=5))
        assert hits_before == []

        # verify (now embedded in ChromaDB)
        await c.tool("verify_task", task_id=tid)
        hits_after = _loads(await c.tool("search_context", query="causal ML", k=5))
        assert len(hits_after) == 1 and hits_after[0]["task_id"] == tid

        # report usage + resources
        await c.tool("report_usage", input_tokens=10, output_tokens=5, cost=0.001, model="m-alpha")

        tasks_text = await c.resource("erebor://tasks")
        tasks = _loads(tasks_text)
        assert tasks[0]["state"] == "verified"

        usage = _loads(await c.resource("erebor://usage"))
        return usage


def test_full_mcp_flow(erebor_env):
    port = erebor_env["port"]
    usage = asyncio.run(_full_flow(port))
    assert usage["tokens_in"] == 10
    assert usage["tokens_out"] == 5
    # per-model breakdown echoes the reported model usage
    by_model = {m["model"]: m for m in usage["by_model"]}
    assert by_model["m-alpha"]["tokens_in"] == 10
    assert by_model["m-alpha"]["cost"] == 0.001
    # the submit embedded the completed task into the vector store
    assert erebor_env["store"].get_tasks(["verified"])[0].state == "verified"


async def _drilldown_flow(port: int, tmp_path):
    url = f"http://127.0.0.1:{port}/mcp"
    async with EreborClient(url).connect() as c:
        prop = _loads(await c.tool("propose_task", title="T", description="A research task description."))
        tid = prop["task"]["id"]
        await c.tool("approve_task", task_id=tid)
        await c.tool("report_activity", task_id=tid, stage="claim", message="claimed")
        await c.tool("report_transcript", task_id=tid, delta="the raw")
        await c.tool("report_transcript", task_id=tid, delta=" transcript")
        await c.tool("save_artefact", task_id=tid, name="result.md", content="# done", kind="markdown")
        detail = _loads(await c.tool("get_task_detail", task_id=tid))
        return tid, detail


def test_drilldown_tools(erebor_env, tmp_path):
    port = erebor_env["port"]
    tid, detail = asyncio.run(_drilldown_flow(port, tmp_path))
    assert tid is not None
    assert len(detail["activity"]) == 1
    assert detail["activity"][0]["stage"] == "claim"
    assert detail["transcript"] != []
    assert "".join(d["delta"] for d in detail["transcript"]) == "the raw transcript"
    assert len(detail["artefacts"]) == 1
    assert detail["artefacts"][0]["name"] == "result.md"


def test_claim_adopts_expired_lease(erebor_env, tmp_path):
    port = erebor_env["port"]
    url = f"http://127.0.0.1:{port}/mcp"
    store = erebor_env["store"]
    t = store.add_task("T", "desc", None, 0, "queued", "o")
    # first agent claims it, then its lease is manually lapsed (simulated crash)
    store.claim_next("dead-agent", ttl_seconds=5)
    store._conn.execute("UPDATE tasks SET lease_until=? WHERE id=?", ("2000-01-01T00:00:00+00:00", t.id))
    store._conn.commit()

    async def _drive():
        async with EreborClient(url).connect() as c:
            claimed = _loads(await c.tool("claim_task", agent_id="alive-agent"))
            return claimed

    claimed = asyncio.run(_drive())
    assert claimed["claimed"] is True
    assert claimed["recovered"] is True
    assert claimed["task"]["id"] == t.id
    assert store.get_task(t.id).lease_owner == "alive-agent"


def test_release_saves_partial_result(erebor_env, tmp_path):
    port = erebor_env["port"]
    url = f"http://127.0.0.1:{port}/mcp"
    store = erebor_env["store"]
    t = store.add_task("T", "desc", None, 0, "queued", "o")
    g, _ = store.claim_next("agent-1", ttl_seconds=5)

    async def _drive():
        async with EreborClient(url).connect() as c:
            await c.tool("release_task", task_id=t.id, actor="agent-1", partial_result="my draft work")

    asyncio.run(_drive())
    rt = store.get_task(t.id)
    assert rt.state == "queued" and rt.lease_owner is None
    arts = store.get_artefacts(t.id)
    assert any(a["name"] == "partial_result.md" for a in arts)
    # file written on disk
    p = tmp_path / "art" / f"task-{t.id}" / "partial_result.md"
    assert p.is_file() and "my draft work" in p.read_text()


def test_renew_lease_roundtrip(erebor_env, tmp_path):
    port = erebor_env["port"]
    url = f"http://127.0.0.1:{port}/mcp"
    store = erebor_env["store"]
    store.add_task("T", "desc", None, 0, "queued", "o")
    g, _ = store.claim_next("agent-1", ttl_seconds=5)

    async def _drive():
        async with EreborClient(url).connect() as c:
            ok1 = _loads(await c.tool("renew_lease", task_id=g.id, agent_id="agent-1"))
            ok2 = _loads(await c.tool("renew_lease", task_id=g.id, agent_id="intruder"))
            return ok1, ok2

    ok1, ok2 = asyncio.run(_drive())
    assert ok1["ok"] is True
    assert ok2["ok"] is False


def test_agent_graceful_close_releases_task(erebor_env, tmp_path):
    from erebor.agent_loop import AgentHarness
    from erebor.config import AgentConfig

    port = erebor_env["port"]
    url = f"http://127.0.0.1:{port}/mcp"
    store = erebor_env["store"]
    t = store.add_task("T", "desc", None, 0, "queued", "o")

    cfg = AgentConfig(daemon_endpoint=url)
    cfg.llm.api_key = ""
    h = AgentHarness(cfg, name="a1")

    async def fake_work(c, task, tid, context, resume=""):
        return "draft work produced while closing"

    h._work = fake_work
    h._stop = True  # simulate close request mid-task

    async def _drive():
        async with EreborClient(url).connect() as c:
            return await h._run_once(c)

    asyncio.run(_drive())
    rt = store.get_task(t.id)
    assert rt.state == "queued"  # released, not completed
    assert rt.lease_owner is None
    arts = store.get_artefacts(t.id)
    assert any(a["name"] == "partial_result.md" for a in arts)


def test_agent_resume_context_builds_hint():
    from erebor.agent_loop import AgentHarness
    from erebor.config import AgentConfig

    h = AgentHarness(AgentConfig(), name="x")
    claimed = {"recovered": True, "prior_transcript": ["old ", "output"], "prior_artefacts": ["partial_result.md"]}
    hint = h._resume_context(claimed)
    assert "old output" in hint
    assert "partial_result.md" in hint
    # not recovered -> empty
    assert h._resume_context({"recovered": False}) == ""
    # a follow-up task seeds its parent's partial result even without "recovered"
    hint = h._resume_context({"recovered": False, "resume_context": "parent work abc", "followup_of": 5, "followup_depth": 2})
    assert "parent work abc" in hint
    assert "follow-up #2 of task #5" in hint

def test_requeue_running_tasks_mcp(erebor_env):
    store = erebor_env["store"]
    t = store.add_task("T", "desc", None, 0, "queued", "o")
    g, _ = store.claim_next("agent-1", ttl_seconds=-5)  # lapsed lease -> orphan
    assert store.get_task(t.id).state == "running"
    url = f"http://127.0.0.1:{erebor_env['port']}/mcp"

    async def _drive():
        async with EreborClient(url).connect() as c:
            out = _loads(await c.tool("requeue_running_tasks"))

    asyncio.run(_drive())
    assert store.get_task(t.id).state == "queued"
    assert store.get_task(t.id).lease_owner is None


def test_report_usage_persists_across_restart(erebor_env):
    store = erebor_env["store"]
    url = f"http://127.0.0.1:{erebor_env['port']}/mcp"

    async def _drive():
        async with EreborClient(url).connect() as c:
            await c.tool("report_usage", input_tokens=7, output_tokens=3, cost=0.004)

    asyncio.run(_drive())
    saved = store.get_counters()
    assert saved["tokens_in"] == 7
    assert saved["tokens_out"] == 3
    assert abs(saved["cost"] - 0.004) < 1e-9
    # simulate a daemon restart: fresh Budget seeded from the persisted store counters
    b2 = Budget()
    b2.tokens_in = int(saved.get("tokens_in", 0))
    b2.tokens_out = int(saved.get("tokens_out", 0))
    b2.cost = float(saved.get("cost", 0.0)) or 0.0
    assert b2.tokens_in == 7 and b2.tokens_out == 3
    assert abs(b2.cost - 0.004) < 1e-9


def test_report_usage_with_task_id_tracks_per_task(erebor_env):
    store = erebor_env["store"]
    url = f"http://127.0.0.1:{erebor_env['port']}/mcp"

    async def _drive():
        async with EreborClient(url).connect() as c:
            await c.tool("report_usage", input_tokens=100, output_tokens=50, cost=0.001, model="m1", task_id=7)
            await c.tool("report_usage", input_tokens=20, output_tokens=10, cost=0.002, model="m1", task_id=7)
            await c.tool("report_usage", input_tokens=300, output_tokens=0, cost=0.05, model="m2", task_id=9)

    asyncio.run(_drive())
    by_task = {u["task_id"]: u for u in store.get_usage_by_task()}
    assert set(by_task) == {7, 9}
    assert by_task[7]["tokens_in"] == 120  # accumulated across two reports
    assert by_task[7]["tokens_out"] == 60
    assert abs(by_task[7]["cost"] - 0.003) < 1e-9
    task_usage = {u["model"]: u for u in store.get_task_usage(7)}
    assert task_usage["m1"]["tokens_in"] == 120
    assert abs(task_usage["m1"]["cost"] - 0.003) < 1e-9
    # reports without task_id are still attributed globally, not per-task
    assert len(store.get_usage_by_task()) == 2


def test_orchestrator_pushes_usage_per_record():
    from erebor.config import EreborConfig
    from erebor.orchestrator import Orchestrator

    cfg = EreborConfig()
    cfg.llm.api_key = "x"
    o = Orchestrator(cfg)
    assert o.budget.on_record is not None  # wired by default
    calls = []
    o.budget.on_record = lambda inp, out, cost, model: calls.append((inp, out, cost, model))

    # every record() pushes its own deltas (one call per LLM call), not batched
    o.budget.record(10, 4, None, "m")
    o.budget.record(2, 1, 0.5, "m")
    assert len(calls) == 2
    inp, out, cost, model = calls[0]
    assert inp == 10 and out == 4
    assert abs(cost - 3.9e-06) < 1e-12  # estimated from default pricing (unknown model)
    assert calls[1] == (2, 1, 0.5, "m")
    assert isinstance(o.usage, UsageReporter)
    o.stop()


def test_usage_reporter_persists_to_store(erebor_env):
    store = erebor_env["store"]
    url = f"http://127.0.0.1:{erebor_env['port']}/mcp"
    r = UsageReporter(url)
    r.push(11, 6, 0.01)
    r.stop()
    # background thread sends shortly; poll briefly for persistence
    for _ in range(100):
        c = store.get_counters()
        if int(c.get("tokens_in", 0)) == 11 and int(c.get("tokens_out", 0)) == 6:
            break
        time.sleep(0.02)
    assert int(store.get_counters()["tokens_in"]) == 11
    assert int(store.get_counters()["tokens_out"]) == 6


@pytest.fixture()
def erebor_env_no_embedder(tmp_path):
    store = TaskStore(tmp_path / "t.db")
    vectors = VectorStore(tmp_path / "vs")  # no embedder (e.g. no embeddings api_key)
    server = EreborServer(store, vectors, Budget())
    port = _free_port()

    def _serve():
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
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


def _submit(url, task_id, result):
    async def _drive():
        async with EreborClient(url).connect() as c:
            return _loads(await c.tool("submit_result", task_id=task_id, result=result))
    return asyncio.run(_drive())


def test_submit_result_rejected_when_not_running(erebor_env):
    store = erebor_env["store"]
    t = store.add_task("T", "desc", None, 0, "queued", "o")  # not running
    url = f"http://127.0.0.1:{erebor_env['port']}/mcp"

    resp = _submit(url, t.id, "a result")
    assert resp.get("ok") is False  # graceful, no crash
    assert "not running" in resp.get("error", "")
    assert store.get_task(t.id).state == "queued"  # unchanged


def test_submit_and_verify_without_embedder_still_succeeds(erebor_env_no_embedder):
    store = erebor_env_no_embedder["store"]
    t = store.add_task("T", "desc", None, 0, "queued", "o")
    store.claim_next("agent-1", ttl_seconds=300)
    url = f"http://127.0.0.1:{erebor_env_no_embedder['port']}/mcp"

    resp = _submit(url, t.id, "a real, sufficiently detailed result body.")
    assert resp.get("ok") is True
    assert store.get_task(t.id).state == "completed"
    assert store.get_task(t.id).result  # result saved despite no embedder running

    async def _verify():
        async with EreborClient(url).connect() as c:
            return _loads(await c.tool("verify_task", task_id=t.id))

    v_resp = asyncio.run(_verify())
    assert v_resp.get("ok") is True
    assert store.get_task(t.id).state == "verified"


def test_mark_failed_tolerant_when_state_moved(erebor_env):
    store = erebor_env["store"]
    t = store.add_task("T", "desc", None, 0, "queued", "o")  # not running
    url = f"http://127.0.0.1:{erebor_env['port']}/mcp"

    async def _drive():
        async with EreborClient(url).connect() as c:
            return _loads(await c.tool("mark_failed", task_id=t.id, detail="boom"))

    resp = asyncio.run(_drive())
    assert resp.get("ok") is True  # best-effort, no crash
    assert store.get_task(t.id).state == "queued"


def test_erebor_tasks_lean_list_and_full_detail(erebor_env):
    """erebor://tasks must stay under the SSE size limit and drop heavy bodies, while
    get_task_detail still returns the full result/description."""
    port = erebor_env["port"]
    store = erebor_env["store"]
    # seed a large queue with a fat result so a non-lean list would blow the 1 MiB SSE cap
    completed = None
    for i in range(1500):
        t = store.add_task(f"T{i}", "x" * 300, None, 0, "queued", "o")
        if i == 1400:
            t = store.add_task("Fat", "d" * 300, None, 0, "completed", "o")
            store.set_result(t.id, "R" * 60000)
            completed = t
    assert completed is not None

    async def _go():
        async with EreborClient(f"http://127.0.0.1:{port}/mcp").connect() as c:
            raw = await c.resource("erebor://tasks")
            tasks = _loads(raw)
            # payload is a single SSE event; assert it stays well under 1 MiB
            assert len(raw) < 1_000_000, f"lean payload {len(raw)} bytes exceeds the SSE cap"
            # lean: bodies stripped, prose capped
            fat = next(t for t in tasks if t["id"] == completed.id)
            assert fat["result"] == ""
            assert fat["resume_context"] == ""
            assert fat["has_result"] is True
            assert len(fat["description"]) <= 120
            assert len(fat["title"]) <= 60
            # full detail still available on demand
            detail = _loads(await c.tool("get_task_detail", task_id=completed.id))["task"]
            assert detail["result"] == "R" * 60000
            assert detail["description"] == "d" * 300

    asyncio.run(_go())


def test_report_usage_triggers_budget_exhausted_on_daemon(tmp_path):
    from erebor.config import BudgetConfig
    from erebor.store.db import RunState

    store = TaskStore(tmp_path / "t.db")
    store.set_run(RunState(question="Q?", status="running"))
    vectors = VectorStore(tmp_path / "vs", embedder=FakeEmbed())
    budget = Budget(caps=BudgetConfig(max_tokens=100))
    server = EreborServer(store, vectors, budget)
    port = _free_port()

    def _serve():
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        loop.run_until_complete(
            server.server.run_streamable_http_async(host="127.0.0.1", port=port, streamable_http_path="/mcp", stateless_http=True)
        )

    threading.Thread(target=_serve, daemon=True).start()
    for _ in range(50):
        try:
            asyncio.run(connect_and_ping(port))
            break
        except Exception:
            time.sleep(0.1)

    async def _drive():
        async with EreborClient(f"http://127.0.0.1:{port}/mcp").connect() as c:
            await c.tool("report_usage", input_tokens=60, output_tokens=50, model="m")

    asyncio.run(_drive())
    assert store.get_run().status == "budget_exhausted"


def test_claim_task_injects_verified_parent_results(erebor_env):
    from erebor.agent_loop import AgentHarness
    from erebor.config import AgentConfig

    port = erebor_env["port"]
    url = f"http://127.0.0.1:{port}/mcp"
    store = erebor_env["store"]

    parent = store.add_task("Survey papers", "Find papers.", "research", 10, "verified", "o")
    store.set_result(parent.id, "Parent result: Paper A (2024) and Paper B (2025) establish X.")
    child = store.add_task("Extract metrics", "Pull metrics from survey.", "extraction", 5, "queued", "o")
    store.add_dependencies(child.id, [parent.id])

    async def _drive():
        async with EreborClient(url).connect() as c:
            return _loads(await c.tool("claim_task", agent_id="agent-1"))

    claimed = asyncio.run(_drive())
    assert claimed["claimed"] is True
    assert claimed["task"]["id"] == child.id
    assert len(claimed["parent_results"]) == 1
    assert claimed["parent_results"][0]["id"] == parent.id
    assert "Paper A (2024)" in claimed["parent_results"][0]["result"]

    hint = AgentHarness._resume_context(claimed)
    assert f"Parent Task #{parent.id}: Survey papers" in hint
    assert "Paper A (2024) and Paper B (2025) establish X." in hint


def test_mcp_server_api_key_authentication(tmp_path):
    import httpx
    from erebor.client import call_tool_sync, read_resource_sync
    from erebor.store.db import RunState

    store = TaskStore(tmp_path / "auth.db")
    store.set_run(RunState(question="Protected Q?", status="running"))
    vectors = VectorStore(tmp_path / "vs", embedder=FakeEmbed())
    budget = Budget()
    secret = "erebor-secret-key-42"
    server = EreborServer(store, vectors, budget, api_key=secret)
    port = _free_port()
    url = f"http://127.0.0.1:{port}/mcp"

    def _serve():
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        loop.run_until_complete(
            server.run_streamable_http_async(
                host="127.0.0.1", port=port, streamable_http_path="/mcp", stateless_http=True
            )
        )

    threading.Thread(target=_serve, daemon=True).start()
    for _ in range(50):
        try:
            r = httpx.post(url, json={}, timeout=1.0)
            if r.status_code == 401:
                break
        except Exception:
            time.sleep(0.1)

    # 1. Missing or invalid key rejected with 401 Unauthorized
    r_no_key = httpx.post(url, json={}, timeout=5.0)
    assert r_no_key.status_code == 401
    assert r_no_key.headers.get("www-authenticate") == "Bearer"

    r_bad_bearer = httpx.post(url, json={}, headers={"Authorization": "Bearer wrong-key"}, timeout=5.0)
    assert r_bad_bearer.status_code == 401

    r_bad_xkey = httpx.post(url, json={}, headers={"X-API-Key": "wrong-key"}, timeout=5.0)
    assert r_bad_xkey.status_code == 401

    # 2. X-API-Key header alone passes auth middleware (reaches MCP layer, not 401)
    r_good_xkey = httpx.post(url, json={}, headers={"X-API-Key": secret}, timeout=5.0)
    assert r_good_xkey.status_code != 401

    # 3. Unauthenticated EreborClient fails to connect
    async def _bad_client():
        async with EreborClient(url).connect() as c:
            await c.resource("erebor://run")

    with pytest.raises(Exception):
        asyncio.run(_bad_client())

    # 4. Authenticated EreborClient, read_resource_sync, and call_tool_sync succeed
    run = _loads(read_resource_sync(url, "erebor://run", api_key=secret))
    assert run["question"] == "Protected Q?"

    reg = _loads(call_tool_sync(url, "register_agent", api_key=secret, agent_type="generic", name="auth-agent"))
    assert reg["agent"]["name"] == "auth-agent"



