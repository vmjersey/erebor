from __future__ import annotations

import re
from datetime import datetime, timezone, timedelta

import pytest
from fastapi.testclient import TestClient

from erebor.dashboard.app import build_app
from erebor.llm import Budget
from erebor.store.db import TaskStore
from erebor.store.vectors import VectorStore


@pytest.fixture()
def client(tmp_path):
    store = TaskStore(tmp_path / "t.db")
    vectors = VectorStore(tmp_path / "vs")  # no embedding config -> search disabled, fine for pages
    app = build_app(store, vectors, Budget())
    return TestClient(app), store


def test_task_page_marks_stale_completed(client):
    tc, store = client
    stale = store.add_task("StaleTask", "desc", None, 0, "completed", "agent")
    store.set_result(stale.id, "a sufficiently long result")
    old = (datetime.now(timezone.utc) - timedelta(minutes=5)).isoformat()
    store._conn.execute("UPDATE tasks SET updated_at=? WHERE id=?", (old, stale.id))
    store._conn.commit()

    # fresh completed task (not flagged)
    fresh = store.add_task("FreshTask", "desc", None, 0, "completed", "agent")
    store.set_result(fresh.id, "a sufficiently long result too")

    r = tc.get(f"/task/{stale.id}")
    assert r.status_code == 200
    assert "awaiting verification" in r.text
    assert "StaleTask" in r.text

    r2 = tc.get(f"/task/{fresh.id}")
    assert r2.status_code == 200
    assert "awaiting verification" not in r2.text


def test_queue_page_marks_stale_completed(client):
    tc, store = client
    t = store.add_task("X", "desc", None, 0, "completed", "agent")
    store.set_result(t.id, "a sufficiently long result")
    old = (datetime.now(timezone.utc) - timedelta(minutes=5)).isoformat()
    store._conn.execute("UPDATE tasks SET updated_at=? WHERE id=?", (old, t.id))
    store._conn.commit()

    r = tc.get("/")
    assert r.status_code == 200
    assert "awaiting verification" in r.text
    assert f"/task/{t.id}" in r.text


def test_usage_page_shows_total_and_by_model_breakdown(client):
    tc, store = client
    store.bump_counter("tokens_in", 1000)
    store.bump_counter("tokens_out", 500)
    store.bump_counter("cost", 0.01234)
    store.bump_counter("tokens_in.deepseek/deepseek-flash", 700)
    store.bump_counter("tokens_out.deepseek/deepseek-flash", 400)
    store.bump_counter("cost.deepseek/deepseek-flash", 0.008)
    store.bump_counter("tokens_in.other/model", 300)
    store.bump_counter("tokens_out.other/model", 100)
    store.bump_counter("cost.other/model", 0.00434)

    r = tc.get("/usage")
    assert r.status_code == 200
    assert "Total tokens in" in r.text
    assert "1,000" in r.text  # KPI card total tokens in
    assert "Cost Share by Model" in r.text
    assert "<svg class='sw-donut'" in r.text
    assert "By model" in r.text
    assert "deepseek/deepseek-flash" in r.text
    assert "other/model" in r.text
    assert "700" in r.text
    assert "$0.0080" in r.text
    # sorts by cost desc: deepseek (0.008) first
    assert r.text.index("deepseek/deepseek-flash") < r.text.index("other/model")


def test_usage_page_shows_per_task_rows(client):
    tc, store = client
    store.record_task_usage(1, "m1", 100, 50, 0.001)
    store.record_task_usage(1, "m1", 20, 10, 0.002)
    store.record_task_usage(2, "m2", 300, 0, 0.05)

    r = tc.get("/usage")
    assert r.status_code == 200
    assert "By task" in r.text
    assert "'/task/1'" in r.text
    assert "'/task/2'" in r.text
    # task 1 totals 120 across the two reported rows
    assert "120" in r.text
    # cost-desc order: task 2 (0.05) before task 1 (0.003)
    assert r.text.index("'/task/2'") < r.text.index("'/task/1'")


def test_queue_shows_requeue_count(client):
    tc, store = client
    t = store.add_task("R", "desc", None, 0, "queued", "agent")
    store.incr_requeue_count(t.id)
    store.incr_requeue_count(t.id)

    r = tc.get("/")
    assert r.status_code == 200
    assert "Requeues" in r.text
    assert ">2</td>" in r.text


def test_sidebar_counts_waiting_vs_blocked(client):
    tc, store = client
    store.add_task("Ready1", "d", None, 0, "queued", "a")
    store.add_task("Ready2", "d", None, 0, "queued", "a")
    parent = store.add_task("P", "d", None, 0, "running", "a")
    blocked = store.add_task("Blocked", "d", None, 0, "queued", "a")
    store.add_dependencies(blocked.id, [parent.id])
    store.add_task("Done", "d", None, 0, "verified", "a")
    store.add_task("Dud", "d", None, 0, "failed", "a")

    r = tc.get("/")
    assert r.status_code == 200
    assert "Ready" in r.text
    # 2 ready queued tasks are "ready", 1 queued task is "blocked"
    m = re.search(r"sw-stat-label'>Ready</span><span class='sw-stat-value [a-z]*'>(\d+)</span>", r.text)
    assert m and m.group(1) == "2"
    m = re.search(r"sw-stat-label'>Blocked</span><span class='sw-stat-value [a-z]*'>(\d+)</span>", r.text)
    assert m and m.group(1) == "1"
    # full per-state breakdown is shown (verified + failed counted)
    m = re.search(r"sw-stat-label'>Verified</span><span class='sw-stat-value [a-z]*'>(\d+)</span>", r.text)
    assert m and m.group(1) == "1"
    m = re.search(r"sw-stat-label'>Failed</span><span class='sw-stat-value [a-z]*'>(\d+)</span>", r.text)
    assert m and m.group(1) == "1"
    assert "Awaiting verification" in r.text


def test_sidebar_stats_filter_the_queue(client):
    tc, store = client
    store.add_task("Ready1", "d", None, 0, "queued", "a")
    store.add_task("Ready2", "d", None, 0, "queued", "a")
    parent = store.add_task("P", "d", None, 0, "running", "a")
    blocked = store.add_task("BlockedTask", "d", None, 0, "queued", "a")
    store.add_dependencies(blocked.id, [parent.id])
    v = store.add_task("VerifiedOne", "d", None, 0, "verified", "a")
    r = store.add_task("RunningOne", "d", None, 0, "running", "a")

    # every stat links to its state filter
    idx = tc.get("/")
    for label, target in [
        ("Verified", "state=verified"),
        ("In queue", "state=queued"),
        ("Ready", "state=queued&ready_only=1"),
        ("Blocked", "state=queued&blocked_only=1"),
        ("Running", "state=running"),
    ]:
        assert f"sw-stat-label'>{label}</span>" in idx.text
        assert target in idx.text

    # clicking Verified only shows verified tasks
    rv = tc.get("/?state=verified")
    assert "VerifiedOne" in rv.text
    assert "Ready1" not in rv.text
    assert "RunningOne" not in rv.text

    # Ready filter shows only dependency-ready queued tasks (no blocked task row)
    rr = tc.get("/?state=queued&ready_only=1")
    assert "Ready1" in rr.text and "Ready2" in rr.text
    assert "BlockedTask" not in rr.text

    # Blocked filter shows only the queued task with unmet dependencies
    rb = tc.get("/?state=queued&blocked_only=1")
    assert "BlockedTask" in rb.text
    assert "Ready1" not in rb.text and "Ready2" not in rb.text

    # Running filter shows the running task
    rrun = tc.get("/?state=running")
    assert "RunningOne" in rrun.text
    assert "VerifiedOne" not in rrun.text

    # All resets the filter and shows every task
    ra = tc.get("/")
    for name in ("Ready1", "Ready2", "BlockedTask", "VerifiedOne", "RunningOne"):
        assert name in ra.text


def test_sidebar_marks_active_filter_and_all_link(client):
    tc, store = client
    store.add_task("One", "d", None, 0, "verified", "a")

    # no filter -> 'All' is highlighted
    r = tc.get("/")
    assert "sw-stat active" in r.text
    m = re.search(r"<a class='sw-stat active'[^>]*>\s*<span class='sw-stat-label'>All</span>", r.text)
    assert m

    # a state filter highlights that stat
    r2 = tc.get("/?state=verified")
    m = re.search(r"<a class='sw-stat active'[^>]*>\s*<span class='sw-stat-label'>Verified</span>", r2.text)
    assert m

    # the Ready/Blocked derived filters highlight their own stat
    r3 = tc.get("/?state=queued&ready_only=1")
    m = re.search(r"<a class='sw-stat active'[^>]*>\s*<span class='sw-stat-label'>Ready</span>", r3.text)
    assert m
    r4 = tc.get("/?state=queued&blocked_only=1")
    m = re.search(r"<a class='sw-stat active'[^>]*>\s*<span class='sw-stat-label'>Blocked</span>", r4.text)
    assert m


def test_sidebar_stats_have_hover_tooltip_definitions(client):
    tc, _store = client
    r = tc.get("/")
    assert r.status_code == 200
    for expected in (
        "All tasks in the database across every state.",
        "Queued tasks whose parent dependencies are all verified",
        "Queued tasks waiting on one or more parent dependency tasks",
        "Tasks currently claimed and being executed by an active worker agent.",
        "Tasks completed by an agent and waiting for the orchestrator to verify",
        "Tasks whose results passed orchestrator verification",
    ):
        assert f"data-tooltip='{expected}" in r.text
        assert f"title='{expected}" in r.text


def test_queue_marks_blocked_forever_with_dead_parent(client):
    tc, store = client
    parent = store.add_task("DeadParent", "desc", None, 0, "failed", "orchestrator")
    child = store.add_task("Child", "depends", None, 0, "queued", "agent")
    store.add_dependencies(child.id, [parent.id])

    r = tc.get("/")
    assert r.status_code == 200
    assert "DeadParent" in r.text  # the dead parent shows as the blocker
    assert "never runs" in r.text  # permanently-blocked task is flagged
    # and a merely-waiting task (parent still runnable) is just "blocked", not "never runs"
    p2 = store.add_task("LiveParent", "desc", None, 0, "running", "agent")
    c2 = store.add_task("Child2", "depends", None, 0, "queued", "agent")
    store.add_dependencies(c2.id, [p2.id])
    r2 = tc.get("/")
    assert "queued<br/>(blocked)" in r2.text
    assert r2.text.count("never runs") == 1


def test_orchestrator_page_shows_status_and_activity(client):
    tc, store = client
    store.register_agent("orchestrator", "orchestrator", pid=9, workdir="/tmp", hostname="h", uid="orch-1")
    store.orchestrator_heartbeat("orch-1", "verifying", "verifying task #3", "title")

    r = tc.get("/orchestrator")
    assert r.status_code == 200
    assert "verifying task #3" in r.text
    assert "active" in r.text
    assert "/orchestrator/api" in r.text

    r2 = tc.get("/orchestrator/api")
    data = r2.json()
    assert data["agent"]["status"] == "active"
    assert data["agent"]["status_message"] == "verifying task #3"

    r3 = tc.get("/")
    assert "/orchestrator" in r3.text  # nav tab present


def test_orchestrator_page_stale_when_heartbeat_old(client):
    from datetime import datetime, timedelta, timezone

    tc, store = client
    store.register_agent("orchestrator", "orchestrator", uid="orch-1")
    old = (datetime.now(timezone.utc) - timedelta(seconds=300)).isoformat()
    store._conn.execute("UPDATE agents SET last_seen=? WHERE uid=?", (old, "orch-1"))
    store._conn.commit()

    r = tc.get("/orchestrator")
    assert r.status_code == 200
    assert "stuck" in r.text
    assert tc.get("/orchestrator/api").json()["agent"]["status"] == "stale"


def test_end_task_button_removes_task_without_ending_run(client):
    tc, store = client
    from erebor.store.db import RunState

    store.set_run(RunState(question="Q?", status="running"))
    t1 = store.add_task("T1", "desc", None, 0, "queued", "o")
    t2 = store.add_task("T2", "desc", None, 0, "queued", "o")

    r = tc.post("/end", data={"id": str(t1.id)}, follow_redirects=False)
    assert r.status_code == 303
    assert store.get_task(t1.id).state == "removed"
    assert store.get_task(t2.id).state == "queued"
    assert store.get_run().status == "running"

    # Posting to /end without a task id ends the run itself
    r2 = tc.post("/end", data={}, follow_redirects=False)
    assert r2.status_code == 303
    assert store.get_run().status == "ended"


class _FakeLivePaperLLM:
    """Minimal live-LLM stub for dashboard /create-paper tests."""

    def __init__(self, body_marker: str = "VerifiedTask", *, fail: bool = False) -> None:
        self._body_marker = body_marker
        self._fail = fail
        self._turn = 0

    def has_live_api_key(self) -> bool:
        return True

    def chat_tools(self, _messages, _tools):
        from erebor.llm import ChatResult, ChatToolCall

        if self._fail:
            raise RuntimeError("401 Unauthorized: invalid API key")
        self._turn += 1
        if self._turn == 1:
            return ChatResult(
                content="",
                tool_calls=[
                    ChatToolCall(
                        id="c1",
                        name="set_outline",
                        arguments={
                            "title": f"Paper on {self._body_marker}",
                            "abstract": f"Abstract summarizing {self._body_marker}.",
                            "sections": ["Introduction", "Conclusion"],
                        },
                    ),
                    ChatToolCall(
                        id="c2",
                        name="write_section",
                        arguments={"heading": "Introduction", "content": f"Evidence from {self._body_marker}."},
                    ),
                    ChatToolCall(
                        id="c3",
                        name="write_section",
                        arguments={"heading": "Conclusion", "content": f"Conclusion for {self._body_marker}."},
                    ),
                    ChatToolCall(id="c4", name="finalize_paper", arguments={"summary_note": "done"}),
                ],
            )
        return ChatResult(
            content="",
            tool_calls=[ChatToolCall(id="c5", name="finalize_paper", arguments={"summary_note": "verified"})],
        )

    def chat(self, _messages):
        if self._fail:
            raise RuntimeError("401 Unauthorized: invalid API key")
        return f"Draft content for {self._body_marker}."


def _wait_paper_done(tc: TestClient, timeout: float = 5.0) -> dict:
    import time

    deadline = time.time() + timeout
    last: dict = {}
    while time.time() < deadline:
        last = tc.get("/paper/api").json()
        if not last.get("running"):
            return last
        time.sleep(0.02)
    return last


def test_publish_report_and_artefact_endpoints(tmp_path):
    store = TaskStore(tmp_path / "t.db")
    vectors = VectorStore(tmp_path / "vs")
    art_dir = tmp_path / "art"
    app = build_app(store, vectors, Budget(), artefacts_path=str(art_dir), llm=_FakeLivePaperLLM("VerifiedTask"))
    tc = TestClient(app)

    store.start_run("Does publish work?")
    t = store.add_task("VerifiedTask", "desc", None, 10, "verified", "o")
    store.set_result(t.id, "The verified answer.")
    store.save_artefact(t.id, "notes.md", "# Notes\nHello", "markdown", base_dir=str(art_dir))

    r_view = tc.get(f"/task/{t.id}/artefacts/notes.md")
    assert r_view.status_code == 200
    assert "# Notes" in r_view.text
    assert r_view.text.lower().count("<!doctype html>") == 1

    r_dl = tc.get(f"/task/{t.id}/artefacts/notes.md/download")
    assert r_dl.status_code == 200
    assert r_dl.content == b"# Notes\nHello"

    r_pub = tc.post("/publish-report", follow_redirects=False)
    assert r_pub.status_code == 303
    rs = store.get_run()
    assert rs.status == "answered"
    assert "VerifiedTask" in (rs.final_report or "")

    # Test report page has download button and download endpoint returns file
    r_report = tc.get("/report")
    assert r_report.status_code == 200
    assert "/report/download" in r_report.text
    assert "Download Markdown (.md)" in r_report.text
    assert "Create research paper" in r_report.text

    r_report_dl = tc.get("/report/download")
    assert r_report_dl.status_code == 200
    assert r_report_dl.headers["content-disposition"] == 'attachment; filename="report.md"'
    assert "VerifiedTask" in r_report_dl.text

    # Test create paper endpoint and paper page
    r_paper_pre = tc.get("/paper")
    assert r_paper_pre.status_code == 200
    assert "Create Research Paper" in r_paper_pre.text

    r_create = tc.post("/create-paper", follow_redirects=False)
    assert r_create.status_code == 303
    assert r_create.headers["location"] == "/paper"
    snap = _wait_paper_done(tc)
    assert not snap.get("error")

    r_paper = tc.get("/paper")
    assert r_paper.status_code == 200
    assert "Research Paper" in r_paper.text
    assert "/paper/download" in r_paper.text
    assert "Re-generate paper" in r_paper.text
    assert "VerifiedTask" in r_paper.text

    # Paper download
    r_p_dl = tc.get("/paper/download")
    assert r_p_dl.status_code == 200
    assert r_p_dl.headers["content-disposition"] == 'attachment; filename="paper.md"'
    assert "VerifiedTask" in r_p_dl.text

    # Report page now has View Research Paper link
    r_rep_post = tc.get("/report")
    assert "View Research Paper" in r_rep_post.text
    assert "Re-create Paper" in r_rep_post.text


def test_analytics_page_computes_verification_and_cost_metrics(client):
    tc, store = client
    t1 = store.add_task("Code OK", "d", "code", 10, "verified", "o")
    t2 = store.add_task("Code Retry", "d", "code", 10, "verified", "o")
    store.incr_requeue_count(t2.id)
    t3 = store.add_task("Planner Fail", "d", "planner", 10, "failed", "o")
    store.record_task_usage(t1.id, "m1", 100, 50, 0.02)
    store.record_task_usage(t2.id, "m1", 200, 100, 0.04)
    store.record_task_usage(t3.id, "m1", 300, 150, 0.06)

    r = tc.get("/analytics")
    assert r.status_code == 200
    assert "Run Analytics" in r.text
    assert "66.7%" in r.text  # 2 verified / 3 terminal judged
    assert "50.0%" in r.text  # 1 first-pass / 2 verified
    assert "$0.0600" in r.text  # productive spend and failed spend
    assert "code" in r.text and "planner" in r.text
    assert "Performance &amp; Cost by Difficulty" in r.text
    assert "diff-easy" in r.text and "diff-medium" in r.text and "diff-hard" in r.text
    assert "Task State Distribution" in r.text
    assert "Cost by Agent Type" in r.text
    assert "<svg class='sw-donut'" in r.text


def test_queue_search_agent_filter_and_semantic_pills(client):
    tc, store = client
    t1 = store.add_task("Graph Benchmark", "Compare triangle counting", "code", 0, "verified", "o")
    t2 = store.add_task("Citation Matrix", "Extract paper metadata", "extraction", 0, "running", "o")
    t3 = store.add_task("Draft Synthesis", "Combine verified sections", "synthesis", 0, "completed", "o")
    t4 = store.add_task("Copy Edit", "Clean up prose", "editor", 0, "queued", "o")

    r = tc.get("/")
    assert r.status_code == 200
    assert "state-verified" in r.text
    assert "state-running" in r.text
    assert "state-completed" in r.text
    assert "state-queued" in r.text
    assert "chip-extraction" in r.text
    assert "chip-synthesis" in r.text
    assert "chip-editor" in r.text
    assert "sw-btn-danger" in r.text
    assert "confirm(" in r.text

    # Search by title/description
    rq = tc.get("/?q=triangle")
    assert "Graph Benchmark" in rq.text
    assert "Citation Matrix" not in rq.text

    # Search by #id
    rid = tc.get(f"/?q=%23{t2.id}")
    assert "Citation Matrix" in rid.text
    assert "Graph Benchmark" not in rid.text

    # Filter by agent_type
    ra = tc.get("/?agent_type=extraction")
    assert "Citation Matrix" in ra.text
    assert "Graph Benchmark" not in ra.text
    assert "Clear" in ra.text


def test_task_detail_manage_controls_and_human_sizes(tmp_path):
    from erebor.config import BudgetConfig

    store = TaskStore(tmp_path / "t.db")
    vectors = VectorStore(tmp_path / "vs")
    art_dir = tmp_path / "art"
    budget = Budget(caps=BudgetConfig(max_tokens=10_000, max_money=5.0))
    app = build_app(store, vectors, budget, artefacts_path=str(art_dir))
    tc = TestClient(app)

    t = store.add_task("BigArtefactTask", "old description", "code", 5, "queued", "o")
    store.save_artefact(t.id, "data.txt", "x" * 2048, "text", base_dir=str(art_dir))

    r = tc.get(f"/task/{t.id}")
    assert r.status_code == 200
    assert "Manage Task" in r.text
    assert "2.0 KB" in r.text

    # Update priority and redirect back to task page
    rp = tc.post("/set-priority", data={"id": str(t.id), "priority": "42", "next": f"/task/{t.id}"}, follow_redirects=False)
    assert rp.status_code == 303
    assert rp.headers["location"] == f"/task/{t.id}"
    assert store.get_task(t.id).priority == 42

    # Update description and redirect back to task page
    rd = tc.post("/edit-desc", data={"id": str(t.id), "description": "updated description", "next": f"/task/{t.id}"}, follow_redirects=False)
    assert rd.status_code == 303
    assert rd.headers["location"] == f"/task/{t.id}"
    assert store.get_task(t.id).description == "updated description"

    # Usage page shows budget gauges when caps are configured
    store.bump_counter("tokens_in", 2500)
    store.bump_counter("cost", 1.25)
    ru = tc.get("/usage")
    assert ru.status_code == 200
    assert "cap 10,000" in ru.text
    assert "cap $5.00" in ru.text
    assert "sw-gauge-fill" in ru.text


def test_agents_page_kpi_summary_and_chips(client):
    tc, store = client
    store.register_agent("worker-1", "extraction", pid=123, workdir="/tmp/w1", hostname="h", uid="u-1")
    store.register_agent("worker-2", "code", pid=456, workdir="/tmp/w2", hostname="h", uid="u-2")

    # worker-1 is actively running a task with activity + usage
    t_run = store.add_task("Benchmark Solver", "run podman script", "code", 10, "queued", "o", difficulty="hard")
    store.claim_next("u-1", ttl_seconds=240)
    store.add_activity(t_run.id, "claim", "worker-1 claimed task [hard] (model=gpt-4o)", "Benchmark Solver")
    store.add_activity(t_run.id, "tool", "podman/execute -> 842 chars", "")
    store.add_activity(t_run.id, "llm_start", "writing final result via gpt-4o", "")
    store.record_task_usage(t_run.id, "gpt-4o", 4000, 1200, 0.025)

    # worker-2 is idle but previously worked on a verified task
    t_prev = store.add_task("Prior Baseline", "lit review", "research", 5, "verified", "o")
    store.add_activity(t_prev.id, "claim", "worker-2 claimed task [easy] (model=gpt-4o-mini)", "Prior Baseline")

    r = tc.get("/agents")
    assert r.status_code == 200
    assert "Total Agents" in r.text
    assert "Working" in r.text
    assert "Idle" in r.text
    assert "Benchmark Solver" in r.text
    assert "writing final result via gpt-4o" in r.text
    assert "podman/execute" in r.text
    assert "5,200 tok" in r.text
    assert "$0.0250" in r.text
    assert "lease " in r.text
    assert "Inspect task" in r.text
    assert "Prior Baseline" in r.text
    assert "1 claimed" in r.text

    # Filter working vs idle
    rw = tc.get("/agents?status=working")
    assert "worker-1" in rw.text
    assert "worker-2" not in rw.text

    ri = tc.get("/agents?status=idle")
    assert "worker-2" in ri.text
    assert "worker-1" not in ri.text


def test_memory_explorer_search_and_api(tmp_path):
    def fake_embed(text: str) -> list[float]:
        t = text.lower()
        return [
            1.0 if "hodge" in t else 0.0,
            1.0 if "graph" in t else 0.0,
            0.1,
        ]

    store = TaskStore(tmp_path / "t.db")
    vectors = VectorStore(tmp_path / "vs", embedder=fake_embed, max_distance=0.75)
    app = build_app(store, vectors, Budget())
    tc = TestClient(app)

    t1 = store.add_task("Hodge Obstruction", "Infinitesimal lifting", "planner", 5, "verified", "o")
    t2 = store.add_task("Graph Triangles", "Streaming estimator", "code", 5, "verified", "o")
    vectors.upsert(f"task-{t1.id}", "Hodge Obstruction: Gauss-Manin lifting over Artin rings.", {"task_id": t1.id, "title": t1.title, "agent_type": "planner"})
    vectors.upsert(f"task-{t2.id}", "Graph Triangles: sub-quadratic streaming algorithm.", {"task_id": t2.id, "title": t2.title, "agent_type": "code"})

    # Landing page (no query) shows KPIs, nav link, and recently verified tasks
    r0 = tc.get("/memory")
    assert r0.status_code == 200
    assert "Verified Memory Explorer" in r0.text
    assert "Indexed Chunks" in r0.text
    assert "Recently Verified Tasks in Memory" in r0.text
    assert "Find similar" in r0.text
    assert "Auto-refresh paused on this page" in r0.text

    # Semantic search highlights query terms and returns ranked match
    r1 = tc.get("/memory?q=Hodge+lifting")
    assert r1.status_code == 200
    assert f"/task/{t1.id}" in r1.text
    assert "Hodge Obstruction" in r1.text
    assert "<mark class='sw-hl'>Hodge</mark>" in r1.text
    assert "% match" in r1.text

    # Agent type filter narrows results
    r2 = tc.get("/memory?q=Hodge&agent_type=code&max_distance=2.00")
    assert r2.status_code == 200
    assert "Graph Triangles" in r2.text
    assert "Hodge Obstruction" not in r2.text

    # JSON API endpoint
    api = tc.get("/memory/api?q=graph&k=5")
    assert api.status_code == 200
    data = api.json()
    assert data["ok"] is True
    assert data["indexed_chunks"] == 2
    assert data["count"] >= 1
    assert data["hits"][0]["task_id"] == t2.id

    # Graceful handling when vector store is disabled
    app_no_vec = build_app(store, None, Budget())
    tc_nv = TestClient(app_no_vec)
    r_nv = tc_nv.get("/memory?q=anything")
    assert r_nv.status_code == 200
    assert "Vector store is not enabled" in r_nv.text

    # Knowledge Graph tab & API inside /memory
    store.ingest_kg_payload(
        t1.id,
        {
            "nodes": [
                {"name": "Gauss-Manin", "kind": "Theorem", "summary": "Infinitesimal lifting criterion"},
                {"name": "Artin Ring", "kind": "Symbol", "summary": "Truncated local ring A_k"},
            ],
            "edges": [
                {
                    "src": "Gauss-Manin",
                    "src_kind": "Theorem",
                    "relation": "USES_SYMBOL",
                    "dst": "Artin Ring",
                    "dst_kind": "Symbol",
                }
            ],
        },
    )
    rg = tc.get("/memory?tab=graph")
    assert rg.status_code == 200
    assert ">Knowledge Graph</a>" in rg.text
    assert "Knowledge Graph (" not in rg.text
    assert "Canonical Entities" in rg.text
    assert "Gauss-Manin" in rg.text
    assert "USES_SYMBOL" in rg.text
    assert "Artin Ring" in rg.text

    rg_filter = tc.get("/memory?tab=graph&kind=Symbol")
    assert "Artin Ring" in rg_filter.text
    assert "Infinitesimal lifting criterion" not in rg_filter.text

    kg_api = tc.get("/memory/kg/api?q=Gauss-Manin")
    assert kg_api.status_code == 200
    kdata = kg_api.json()
    assert kdata["count"] == 1
    assert kdata["nodes"][0]["outgoing"][0]["target"] == "Artin Ring"

    # Interactive force-directed canvas + graph endpoint
    assert "id='kg-canvas'" in rg.text
    assert "id='kg-inspector'" in rg.text
    g_api = tc.get("/memory/kg/graph?kind=Theorem")
    assert g_api.status_code == 200
    gdata = g_api.json()
    node_names = {n["name"] for n in gdata["nodes"]}
    # Includes matched Theorem + 1-hop Symbol neighbor + connecting edge
    assert "Gauss-Manin" in node_names
    assert "Artin Ring" in node_names
    assert len(gdata["edges"]) == 1
    assert gdata["edges"][0]["relation"] == "USES_SYMBOL"


def test_dag_requeue_steering_and_paper_html(client):
    tc, store = client
    p = store.add_task("Root Task", "d", "research", 10, "verified", "o")
    store.set_result(p.id, "Root verified result.")
    ch = store.add_task("Child Task", "d", "code", 5, "queued", "o")
    store.add_dependencies(ch.id, [p.id])

    # /dag page and /dag/api
    r_dag = tc.get("/dag")
    assert r_dag.status_code == 200
    assert "Task Dependency DAG" in r_dag.text
    assert "id='dag-canvas'" in r_dag.text
    dag_data = tc.get("/dag/api").json()
    assert len(dag_data["nodes"]) == 2
    assert dag_data["edges"] == [{"src": p.id, "dst": ch.id}]
    depths = {n["id"]: n["depth"] for n in dag_data["nodes"]}
    assert depths == {p.id: 0, ch.id: 1}

    # Requeue button on /task/{id} and POST /requeue
    r_td = tc.get(f"/task/{p.id}")
    assert "Requeue Task" in r_td.text
    r_req = tc.post("/requeue", data={"id": str(p.id), "next": f"/task/{p.id}"}, follow_redirects=False)
    assert r_req.status_code == 303
    assert store.get_task(p.id).state == "queued"
    assert store.get_task(p.id).result == ""

    # Human steering: awaiting_steering banner + POST /expand-tasks
    store.start_run("Test Q")
    store.set_steering(awaiting=True)
    r_idx = tc.get("/")
    assert "Awaiting Steering" in r_idx.text
    r_exp = tc.post("/expand-tasks", data={"count": "7", "next": "/run"}, follow_redirects=False)
    assert r_exp.status_code == 303
    rs = store.get_run()
    assert rs.expand_request == 7
    assert rs.awaiting_steering is False

    # /paper/api returns rendered paper_html
    store.save_paper("# Title\n\n**Bold** finding.")
    papi = tc.get("/paper/api").json()
    assert "<h1>Title</h1>" in papi["paper_html"]
    assert "<strong>Bold</strong>" in papi["paper_html"]


def test_queue_controls_start_pause_stop(client):
    tc, store = client

    t1 = store.add_task("Task 1", "Desc 1", "research", 1, "queued", "orch")

    # Idle with question set -> Start enabled, Pause & Stop disabled
    rs = store.get_run()
    rs.question = "What is the optimal bound?"
    rs.status = "idle"
    store.set_run(rs)

    r_idle = tc.get("/")
    assert "Controls" in r_idle.text
    assert "action='/run/start'" in r_idle.text
    assert "action='/run/pause'" in r_idle.text
    assert "action='/run/stop'" in r_idle.text
    assert "return confirm(" in r_idle.text

    # POST /run/start starts the idle run
    r_start = tc.post("/run/start", data={"next": "/"}, follow_redirects=False)
    assert r_start.status_code == 303
    assert store.get_run().status == "running"

    # POST /run/pause soft-pauses the run and blocks claim_next
    r_pause = tc.post("/run/pause", data={"next": "/"}, follow_redirects=False)
    assert r_pause.status_code == 303
    assert store.get_run().status == "paused"
    assert store.claim_next("worker-1") is None

    # POST /run/start resumes the paused run so claim_next succeeds again
    r_resume = tc.post("/run/start", data={"next": "/"}, follow_redirects=False)
    assert r_resume.status_code == 303
    assert store.get_run().status == "running"
    claimed = store.claim_next("worker-1")
    assert claimed is not None and claimed[0].id == t1.id

    # POST /run/stop ends the run and prevents new claims
    store.add_task("Task 2", "Desc 2", "research", 1, "queued", "orch")
    r_stop = tc.post("/run/stop", data={"next": "/"}, follow_redirects=False)
    assert r_stop.status_code == 303
    assert store.get_run().status == "ended"
    assert store.claim_next("worker-2") is None

    # Start does not reopen an ended run
    tc.post("/run/start", data={"next": "/"}, follow_redirects=False)
    assert store.get_run().status == "ended"


def test_dashboard_phase1_security_and_http_fixes(client):
    tc, store = client

    # Open redirect blocked on /run/start, /run/pause, /run/stop
    for ep in ("/run/start", "/run/pause", "/run/stop"):
        resp = tc.post(ep, data={"next": "//evil.example/phish"}, follow_redirects=False)
        assert resp.status_code == 303
        assert resp.headers["location"] == "/"

    # Missing task returns 404
    r_missing = tc.get("/task/99999")
    assert r_missing.status_code == 404

    # Invalid state transition returns 400 (not 500)
    t = store.add_task("T", "d", "research", 1, "queued", "o")
    r_bad_state = tc.post("/set-state", data={"id": str(t.id), "state": "verified"}, follow_redirects=False)
    assert r_bad_state.status_code == 400

    # Invalid SSE stream kind returns 400
    r_bad_stream = tc.get(f"/task/{t.id}/stream?kind=bogus")
    assert r_bad_stream.status_code == 400


def test_create_paper_autowrites_paper_md_to_artefacts(tmp_path):
    store = TaskStore(tmp_path / "p.db")
    vectors = VectorStore(tmp_path / "vs")
    art_dir = tmp_path / "art"
    app = build_app(store, vectors, Budget(), artefacts_path=str(art_dir), llm=_FakeLivePaperLLM("Verified Finding"))
    tc = TestClient(app)

    store.start_run("Test auto-write question?")
    t = store.add_task("Verified Finding", "d", "research", 10, "verified", "o")
    store.set_result(t.id, "Concrete verified evidence for the paper.")
    store.finalize_report()

    resp = tc.post("/create-paper", follow_redirects=False)
    assert resp.status_code == 303
    snap = _wait_paper_done(tc)
    assert not snap.get("error")
    paper_file = art_dir / "paper.md"
    assert paper_file.is_file()
    assert "Verified Finding" in paper_file.read_text(encoding="utf-8")


def test_create_paper_fails_without_verified_llm(tmp_path):
    from erebor.config import LLMConfig
    from erebor.llm import LLMClient

    store = TaskStore(tmp_path / "nollm.db")
    vectors = VectorStore(tmp_path / "vs")
    art_dir = tmp_path / "art"
    store.start_run("Question without LLM?")
    t = store.add_task("Finding", "d", "research", 10, "verified", "o")
    store.set_result(t.id, "Evidence.")
    store.finalize_report()

    # 1. No LLM configured on daemon -> 503, no paper written
    tc_none = TestClient(build_app(store, vectors, Budget(), artefacts_path=str(art_dir), llm=None))
    r1 = tc_none.post("/create-paper", follow_redirects=False)
    assert r1.status_code == 503
    assert "api_key" in r1.text.lower()
    assert not store.get_run().final_paper
    assert not (art_dir / "paper.md").exists()

    # 2. LLM client with empty api_key -> 503, no paper written
    empty_llm = LLMClient(LLMConfig(api_key="   "), Budget())
    tc_empty = TestClient(build_app(store, vectors, Budget(), artefacts_path=str(art_dir), llm=empty_llm))
    r2 = tc_empty.post("/create-paper", follow_redirects=False)
    assert r2.status_code == 503
    assert not store.get_run().final_paper
    assert not (art_dir / "paper.md").exists()

    # 3. LLM with failing/invalid API key -> error recorded, NO deterministic fallback written
    tc_fail = TestClient(
        build_app(store, vectors, Budget(), artefacts_path=str(art_dir), llm=_FakeLivePaperLLM(fail=True))
    )
    r3 = tc_fail.post("/create-paper", follow_redirects=False)
    assert r3.status_code == 303
    snap = _wait_paper_done(tc_fail)
    assert snap.get("error") and "401 Unauthorized" in snap["error"]
    assert not store.get_run().final_paper
    assert not (art_dir / "paper.md").exists()


def test_analytics_skill_effectiveness_table(client):
    tc, store = client
    t1 = store.add_task("Proof 1", "d", "planner", 10, "verified", "o")
    t2 = store.add_task("Proof 2", "d", "planner", 10, "verified", "o")
    store.incr_requeue_count(t2.id)
    t3 = store.add_task("Proof 3", "d", "planner", 10, "failed", "o")
    store.record_task_usage(t1.id, "m1", 100, 50, 0.02)
    store.record_task_usage(t2.id, "m1", 100, 50, 0.03)
    store.record_task_usage(t3.id, "m1", 100, 50, 0.05)

    store.add_activity(t1.id, "skill", "loaded skill 'math-verifier' (400 chars)", detail="math-verifier")
    store.add_activity(t2.id, "skill", "loaded skill 'math-verifier' (400 chars)", detail="math-verifier")
    store.add_activity(t3.id, "skill", "loaded skill 'math-verifier' (400 chars)", detail="math-verifier")

    r = tc.get("/analytics")
    assert r.status_code == 200
    assert "Skill Effectiveness" in r.text
    assert "<code>math-verifier</code>" in r.text
    assert "67%" in r.text   # 2 verified / 3 judged
    assert "50%" in r.text   # 1 first-pass / 2 verified
    assert "$0.1000" in r.text


def test_queue_summary_all_link_clears_active_filter(client):
    tc, store = client
    store.add_task("Alpha queued item", "d1", "research", 10, "queued", "o")
    store.add_task("Beta verified item", "d2", "research", 10, "verified", "o")

    r_filtered = tc.get("/?state=verified")
    assert r_filtered.status_code == 200
    assert "Beta verified item" in r_filtered.text
    assert "Alpha queued item" not in r_filtered.text
    # "All" tile must link to "/" (never empty href="", which preserves ?state=verified in browsers)
    assert "href='/'" in r_filtered.text
    assert "href=''" not in r_filtered.text

    r_all = tc.get("/")
    assert r_all.status_code == 200
    assert "Alpha queued item" in r_all.text
    assert "Beta verified item" in r_all.text


def test_kg_directional_filter_bar_and_apis(client):
    tc, store = client
    t1 = store.add_task("T1", "d", "research", 10, "verified", "o")
    store.ingest_kg_payload(
        t1.id,
        {
            "nodes": [
                {"name": "Thm A", "kind": "Theorem", "summary": "Proves stability"},
                {"name": "Alg B", "kind": "Algorithm", "summary": "Implements Thm A"},
                {"name": "Iso C", "kind": "Citation", "summary": "Unlinked citation"},
            ],
            "edges": [
                {"src": "Alg B", "src_kind": "Algorithm", "relation": "IMPLEMENTS", "dst": "Thm A", "dst_kind": "Theorem"},
            ],
        },
    )

    # Filter bar renders both directional entity dropdowns (src_kind, dst_kind) and relation dropdown
    r_page = tc.get("/memory?tab=graph")
    assert r_page.status_code == 200
    assert "name='src_kind'" in r_page.text
    assert "name='relation'" in r_page.text
    assert "name='dst_kind'" in r_page.text
    assert "IMPLEMENTS (1)" in r_page.text
    assert "PROVES (0)" in r_page.text

    # Filtering by Algorithm --[IMPLEMENTS]--> Theorem shows Alg B & Thm A, hides unlinked Iso C
    r_match = tc.get("/memory?tab=graph&src_kind=Algorithm&relation=IMPLEMENTS&dst_kind=Theorem")
    assert r_match.status_code == 200
    assert "Alg B" in r_match.text
    assert "Thm A" in r_match.text
    assert "Iso C" not in r_match.text
    assert "src_kind=Algorithm&relation=IMPLEMENTS&dst_kind=Theorem" in r_match.text

    # Reversed direction returns 0 nodes on both /memory/kg/api and /memory/kg/graph
    api_rev = tc.get("/memory/kg/api?src_kind=Theorem&relation=IMPLEMENTS&dst_kind=Algorithm").json()
    assert api_rev["count"] == 0
    g_rev = tc.get("/memory/kg/graph?src_kind=Theorem&relation=IMPLEMENTS&dst_kind=Algorithm").json()
    assert g_rev["nodes"] == []
    assert g_rev["edges"] == []

    # Forward direction on /memory/kg/graph returns matching subgraph only
    g_fwd = tc.get("/memory/kg/graph?src_kind=Algorithm&relation=IMPLEMENTS&dst_kind=Theorem").json()
    assert {n["name"] for n in g_fwd["nodes"]} == {"Alg B", "Thm A"}
    assert len(g_fwd["edges"]) == 1


def test_orchestrator_tab_direction_and_qa_boxes(client):
    tc, store = client
    store.register_agent("orchestrator", "orchestrator", uid="orch-uid-1")
    store.orchestrator_heartbeat("orch-uid-1", "active", "orchestrator running")

    r0 = tc.get("/orchestrator")
    assert r0.status_code == 200
    assert "Active Direction" in r0.text
    assert "Ask About the Swarm" in r0.text

    # Save Direction only (does not enqueue a direction-spawn message)
    r_save = tc.post(
        "/orchestrator/direction",
        data={"direction": "Focus on bounded-density grids", "action": "save"},
        follow_redirects=False,
    )
    assert r_save.status_code == 303
    assert store.get_run().steering_direction == "Focus on bounded-density grids"
    assert store.get_orchestrator_messages() == []

    # Save & Create Tasks updates direction AND enqueues a pending direction message
    r_spawn = tc.post(
        "/orchestrator/direction",
        data={"direction": "Benchmark against Jump Point Search", "action": "spawn"},
        follow_redirects=False,
    )
    assert r_spawn.status_code == 303
    assert store.get_run().steering_direction == "Benchmark against Jump Point Search"
    msgs = store.get_orchestrator_messages()
    assert len(msgs) == 1 and msgs[0]["kind"] == "direction" and msgs[0]["status"] == "pending"

    # Ask About the Swarm enqueues a pending question message
    r_ask = tc.post("/orchestrator/ask", data={"prompt": "What is blocking the queue?"}, follow_redirects=False)
    assert r_ask.status_code == 303
    api = tc.get("/orchestrator/api").json()
    assert api["run"]["steering_direction"] == "Benchmark against Jump Point Search"
    assert len(api["messages"]) == 2
    assert api["messages"][1]["kind"] == "question"
    assert api["messages"][1]["prompt"] == "What is blocking the queue?"

    # Clear direction & clear Q&A history
    tc.post("/orchestrator/direction", data={"direction": "", "action": "clear"}, follow_redirects=False)
    assert store.get_run().steering_direction == ""
    tc.post("/orchestrator/ask/clear", follow_redirects=False)
    assert store.get_orchestrator_messages() == []


def test_paper_version_history_view_and_download(client):
    tc, store = client
    store.add_task("T1", "d", "research", 10, "verified", "o")
    store.save_paper("# First Draft Paper\n\nInitial findings v1.")
    store.add_task("T2", "d", "code", 10, "verified", "o")
    store.save_paper("# Second Revised Paper\n\nUpdated findings v2 with benchmarks.")

    versions = store.list_paper_versions()
    assert [v["version"] for v in versions] == [2, 1]
    assert versions[0]["title"] == "Second Revised Paper"
    assert versions[0]["verified_tasks"] == 2
    assert versions[1]["title"] == "First Draft Paper"
    assert versions[1]["verified_tasks"] == 1

    # /paper shows latest (v2) plus Paper History table with v2 and v1
    r_latest = tc.get("/paper")
    assert r_latest.status_code == 200
    assert "Paper History" in r_latest.text
    assert "Updated findings v2 with benchmarks." in r_latest.text
    assert "First Draft Paper" in r_latest.text
    assert "/paper?v=1" in r_latest.text
    assert "/paper/download?v=1" in r_latest.text

    # /paper?v=1 displays the archived v1 paper with Back to latest link
    r_v1 = tc.get("/paper?v=1")
    assert r_v1.status_code == 200
    assert "Initial findings v1." in r_v1.text
    assert "v1 (archived)" in r_v1.text
    assert "Back to latest" in r_v1.text

    # /paper/download?v=1 downloads v1 as paper-v1.md; /paper/download downloads latest as paper.md
    dl_v1 = tc.get("/paper/download?v=1")
    assert dl_v1.status_code == 200
    assert "Initial findings v1." in dl_v1.text
    assert dl_v1.headers["content-disposition"] == 'attachment; filename="paper-v1.md"'

    dl_latest = tc.get("/paper/download")
    assert dl_latest.status_code == 200
    assert "Updated findings v2" in dl_latest.text
    assert dl_latest.headers["content-disposition"] == 'attachment; filename="paper.md"'

    # /paper/api includes versions metadata and supports ?v=N for in-place loading; unknown version returns 404
    papi = tc.get("/paper/api").json()
    assert len(papi["versions"]) == 2
    assert papi["is_latest"] is True
    papi_v1 = tc.get("/paper/api?v=1").json()
    assert papi_v1["version"] == 1
    assert papi_v1["is_latest"] is False
    assert "Initial findings v1." in papi_v1["paper"]
    assert "Initial findings v1." in papi_v1["paper_html"]
    assert tc.get("/paper/api?v=99").status_code == 404
    assert tc.get("/paper?v=99").status_code == 404
    assert tc.get("/paper/download?v=99").status_code == 404

    # Partial progress saves (archive=False) update live preview without creating extra version rows
    store.save_paper("# Partial draft...", archive=False)
    assert len(store.list_paper_versions()) == 2


def test_memory_page_displays_verified_memory_tokens_card(client):
    tc, store = client
    t1 = store.add_task("Verified 1", "Desc 1", "research", 10, "verified", "o")
    store.set_result(t1.id, "A" * 400)
    t2 = store.add_task("Queued 2", "Desc 2", "research", 10, "queued", "o")
    store.set_result(t2.id, "B" * 4000)  # not verified -> must NOT be counted

    expected_chars = len(f"Verified 1\nDesc 1\n===RESULT===\n{'A' * 400}")
    expected_tokens = max(1, expected_chars // 4)

    r = tc.get("/memory")
    assert r.status_code == 200
    assert "Memory Tokens" in r.text
    assert f"~{expected_tokens:,}" in r.text
    assert f"{expected_chars:,} chars across 1 verified" in r.text


def test_orchestrator_direction_custom_task_count(client):
    tc, store = client
    r0 = tc.get("/orchestrator")
    assert r0.status_code == 200
    assert "name='count'" in r0.text

    r1 = tc.post(
        "/orchestrator/direction",
        data={"direction": "Run large-N JPS and MovingAI benchmarks", "action": "spawn", "count": "12"},
        follow_redirects=False,
    )
    assert r1.status_code == 303
    msgs = store.get_orchestrator_messages()
    assert len(msgs) == 1
    assert msgs[0]["kind"] == "direction"
    assert msgs[0]["requested_count"] == 12

    r2 = tc.get("/orchestrator")
    assert r2.status_code == 200
    assert "Direction &rarr; 12 Tasks" in r2.text


def test_analytics_tasks_solved_by_model_card(client):
    tc, store = client
    t1 = store.add_task("Easy task", "d1", "research", 10, "verified", "o")
    t2 = store.add_task("Escalated task", "d2", "code", 10, "verified", "o")
    store.incr_requeue_count(t2.id)
    t3 = store.add_task("Failed task", "d3", "code", 10, "failed", "o")

    # t1 solved by fast-model via task_usage
    store.record_task_usage(t1.id, "fast-model", 500, 200, 0.01)
    # t2 first attempted by fast-model, then escalated & solved by pro-model (latest claim wins!)
    store.add_activity(t2.id, "claim", "w1 claimed task (model=fast-model)")
    store.record_task_usage(t2.id, "fast-model", 400, 100, 0.01)
    store.add_activity(t2.id, "claim", "w2 claimed task (model=pro-model)")
    store.record_task_usage(t2.id, "pro-model", 800, 400, 0.05)
    # t3 failed on fast-model
    store.record_task_usage(t3.id, "fast-model", 300, 100, 0.005)

    stats = {s["model"]: s for s in store.get_model_task_stats()}
    assert stats["pro-model"]["verified"] == 1
    assert stats["pro-model"]["first_pass"] == 0
    assert stats["fast-model"]["verified"] == 1
    assert stats["fast-model"]["failed"] == 1

    r = tc.get("/analytics")
    assert r.status_code == 200
    assert "Tasks Solved by Model" in r.text
    assert "First-Pass Rate by Model" in r.text
    assert "<b>pro-model</b>" in r.text
    assert "<b>fast-model</b>" in r.text
    assert "50%" in r.text  # each solved 1 of 2 verified tasks
    assert "50.0%" in r.text  # fast-model: 1 first-pass out of 2 judged (1 verified + 1 failed)
    assert "0.0%" in r.text   # pro-model: 0 first-pass out of 1 judged (requeued once)


def test_analytics_skill_adoption_breakdown(client):
    tc, store = client
    t1 = store.add_task("T1", "d1", "planner", 10, "verified", "o", difficulty="medium")
    t2 = store.add_task("T2", "d2", "code", 10, "verified", "o", difficulty="hard")
    t3 = store.add_task("T3", "d3", "code", 10, "verified", "o", difficulty="hard")

    store.record_task_usage(t1.id, "hy4-flash", 500, 200, 0.01)
    store.record_task_usage(t2.id, "glm-flash", 600, 250, 0.02)
    store.record_task_usage(t3.id, "glm-flash", 700, 300, 0.02)

    # t1 loads 2 distinct skills; t2 loads 1 skill; t3 loads 0 skills
    store.add_activity(t1.id, "skill", "loaded skill 'math-verifier' (400 chars)", detail="math-verifier")
    store.add_activity(t1.id, "skill", "loaded skill 'algorithm-designer' (500 chars)", detail="algorithm-designer")
    store.add_activity(t2.id, "skill", "loaded skill 'experiment-runner' (450 chars)", detail="experiment-runner")

    stats = {s["model"]: s for s in store.get_model_task_stats()}
    assert stats["hy4-flash"]["skill_tasks"] == 1
    assert stats["hy4-flash"]["multi_skill_tasks"] == 1
    assert stats["glm-flash"]["skill_tasks"] == 1
    assert stats["glm-flash"]["multi_skill_tasks"] == 0

    r = tc.get("/analytics")
    assert r.status_code == 200
    assert "On-Demand Skill Adoption" in r.text
    assert "<b>2 / 3</b> tasks (66.7%) loaded &ge;1 skill" in r.text
    assert "<b>1</b> tasks (33.3%) loaded 2+ distinct skills" in r.text
    assert "<h4>By Model</h4>" in r.text
    assert "<h4>By Difficulty</h4>" in r.text
    assert "<h4>By Agent Type</h4>" in r.text
    assert "100.0%" in r.text  # hy4-flash & medium & planner
    assert "50.0%" in r.text   # glm-flash & hard & code


def test_create_paper_custom_max_turns_override(tmp_path, monkeypatch):
    store = TaskStore(tmp_path / "mt.db")
    vectors = VectorStore(tmp_path / "vs")
    art_dir = tmp_path / "art"
    store.start_run("Custom max turns Q?")
    t = store.add_task("Verified finding", "d", "research", 10, "verified", "o")
    store.set_result(t.id, "Evidence.")
    store.finalize_report()

    seen_max_turns: list[int] = []

    def _fake_gen(report_text, **kw):
        seen_max_turns.append(int(kw.get("max_turns") or 0))
        return "# Custom Turns Paper\n\n## Abstract\n\nDone."

    monkeypatch.setattr("erebor.dashboard.context.generate_research_paper", _fake_gen)
    tc = TestClient(
        build_app(
            store,
            vectors,
            Budget(),
            artefacts_path=str(art_dir),
            llm=_FakeLivePaperLLM(),
            paper_max_turns=40,
        )
    )

    r_page = tc.get("/paper")
    assert r_page.status_code == 200
    assert "name='max_turns'" in r_page.text
    assert "value='40'" in r_page.text

    r_post = tc.post("/create-paper", data={"max_turns": "75"}, follow_redirects=False)
    assert r_post.status_code == 303
    snap = _wait_paper_done(tc)
    assert not snap.get("error")
    assert seen_max_turns == [75]


def test_queue_and_task_artefacts_show_completion_timestamps(tmp_path):
    store = TaskStore(tmp_path / "ts.db")
    vectors = VectorStore(tmp_path / "vs")
    art_dir = tmp_path / "art"
    t_done = store.add_task("Finished task", "d1", "code", 10, "verified", "o")
    t_queued = store.add_task("Pending task", "d2", "code", 5, "queued", "o")
    store.save_artefact(t_done.id, "older.csv", "a,b\n1,2\n", "text", base_dir=str(art_dir))
    store.save_artefact(t_done.id, "newer.csv", "a,b\n3,4\n", "text", base_dir=str(art_dir))

    tc = TestClient(build_app(store, vectors, Budget(), artefacts_path=str(art_dir)))

    r_q = tc.get("/?sort=completed&order=desc")
    assert r_q.status_code == 200
    assert "<th>Completed (UTC)</th>" in r_q.text
    done_ts = (store.get_task(t_done.id).updated_at or "")[:19].replace("T", " ")
    assert done_ts in r_q.text
    assert "Pending task" in r_q.text

    r_t = tc.get(f"/task/{t_done.id}")
    assert r_t.status_code == 200
    assert "<details class='sw-card sw-drawer' open>" in r_t.text
    assert "<summary>Artefacts (2)</summary>" in r_t.text
    assert "max-height:320px; overflow-y:auto" in r_t.text
    assert "<th>Completed (UTC)</th>" in r_t.text
    # Newest artefact appears before older artefact
    assert r_t.text.index("newer.csv") < r_t.text.index("older.csv")
    stored_art = store.get_artefacts(t_done.id)[-1]
    art_ts = (stored_art["created_at"] or "")[:19].replace("T", " ")
    assert art_ts in r_t.text


def test_paper_history_displays_loops_count(tmp_path):
    store = TaskStore(tmp_path / "loops.db")
    store.save_paper("# Legacy Paper\n\nBody.")
    store.save_paper("# Tuned Paper\n\nBody.", turns_used=40, max_turns=50)

    app = build_app(store, None, Budget())
    tc = TestClient(app)

    r = tc.get("/paper")
    assert r.status_code == 200
    assert "<th>Loops</th>" in r.text
    assert "<code>40 / 50</code>" in r.text
    assert "<code>—</code>" in r.text

    api = tc.get("/paper/api").json()
    versions = {v["version"]: v for v in api["versions"]}
    assert versions[2]["turns_used"] == 40
    assert versions[2]["max_turns"] == 50
    assert versions[1]["turns_used"] == 0


def test_paper_viewer_renders_tables_and_math(tmp_path):
    store = TaskStore(tmp_path / "md.db")
    md = (
        "# Math & Tables Paper\n\n"
        "Inline formula $W_{\\text{incl}} = E_h / e_*$ with *italic* text.\n\n"
        "$$\nW(N) = \\frac{N^2 - N + 1}{2N - 1}\n$$\n\n"
        "| $N$ | $E_h$ | $W$ |\n"
        "|---:|---:|---:|\n"
        "| 64 | 4032 | 32.0 |\n"
        "| 128 | 16256 | 64.0 |\n\n"
        "1. First item\n"
        "2. Second item\n"
    )
    store.save_paper(md)
    app = build_app(store, None, Budget())
    tc = TestClient(app)

    r = tc.get("/paper")
    assert r.status_code == 200
    # GFM table rendered as real HTML table with right-aligned numeric cells
    assert "<div class='sw-table-wrap sw-prose-table'><table>" in r.text
    assert "<td style='text-align:right'>4032</td>" in r.text
    # Display math block and inline math preserved intact (no mangled <em> around underscores)
    assert "<div class='sw-math-block'>$$" in r.text
    assert "W_{\\text{incl}} = E_h / e_*" in r.text
    assert "<em>italic</em>" in r.text
    # Ordered list and KaTeX auto-render hook present
    assert "<ol>" in r.text
    assert "renderPaperMath" in r.text
    assert "katex.min.css" in r.text


def test_analytics_daemon_spend_breakdown_and_orchestrator_separation(client):
    tc, store = client
    t1 = store.add_task("Task A", "d", "code", 10, "verified", "o")
    # Total run cost = $1.00: $0.50 task, $0.30 daemon ($0.20 paper + $0.08 kg + $0.02 embeddings), $0.20 orchestrator
    store.record_global_usage(10_000, 5_000, 0.50, "worker-m")
    store.record_task_usage(t1.id, "worker-m", 10_000, 5_000, 0.50)

    store.record_global_usage(8_000, 4_000, 0.20, "daemon-llm")
    store.record_daemon_usage("paper", "daemon-llm", 8_000, 4_000, 0.20)

    store.record_global_usage(4_000, 1_000, 0.08, "daemon-llm")
    store.record_daemon_usage("kg", "daemon-llm", 4_000, 1_000, 0.08)

    store.record_global_usage(20_000, 0, 0.02, "embed-m")
    store.record_daemon_usage("embeddings", "embed-m", 20_000, 0, 0.02)

    store.record_global_usage(5_000, 2_000, 0.20, "orch-m")

    r = tc.get("/analytics")
    assert r.status_code == 200
    assert "Daemon spend" in r.text
    assert "Daemon Spend Breakdown" in r.text
    assert "Paper Generation" in r.text
    assert "KG Extraction" in r.text
    assert "Embeddings" in r.text
    assert "daemon-llm" in r.text
    assert "embed-m" in r.text
    # Total daemon spend = $0.3000 (30.0% of $1.00 total)
    assert "$0.3000" in r.text
    assert "30.0% of total" in r.text
    # KG, remaining daemon (paper+embeddings), and orchestrator are shown separately in Performance by Agent Type
    assert "chip-kg" in r.text
    assert "$0.0800" in r.text
    assert "chip-daemon" in r.text
    assert "$0.2200" in r.text  # remaining daemon ($0.20 paper + $0.02 embeddings)
    assert "chip-orchestrator" in r.text
    assert "$0.2000" in r.text  # orchestrator residual ($1.00 - $0.50 - $0.30)


def test_analytics_daemon_spend_empty_state(client):
    tc, _store = client
    r = tc.get("/analytics")
    assert r.status_code == 200
    assert "Daemon Spend Breakdown" in r.text
    assert "No daemon LLM or embedding spend recorded yet" in r.text


def test_mcp_server_attributes_kg_spend_to_daemon_not_report_usage(tmp_path):
    from types import SimpleNamespace
    from erebor.config import LLMConfig
    from erebor.llm import Budget, LLMClient
    from erebor.mcp_server import EreborServer

    store = TaskStore(tmp_path / "srv.db")
    budget = Budget(pricing={"daemon-m": (1.0, 2.0), "orch-m": (1.0, 2.0)})
    budget.on_record = lambda inp, out, cost, model: store.record_global_usage(inp, out, cost, model)

    llm = LLMClient(LLMConfig(model="daemon-m", api_key="test-key"), budget)
    fake_resp = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content='{"nodes":[{"name":"X","kind":"Symbol","summary":"s"}],"edges":[]}',
                    tool_calls=None,
                ),
                finish_reason="stop",
            )
        ],
        usage=SimpleNamespace(prompt_tokens=1000, completion_tokens=500, cost=0.05),
    )
    llm._client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: fake_resp))
    )

    srv = EreborServer(store, None, budget, llm=llm)
    t = store.add_task("T1", "desc", "research", 0, "verified", "o")
    store.set_result(t.id, "result text")
    srv._index_verified_task(t.id, store.get_task(t.id))

    # Simulate external orchestrator report_usage (must NOT be attributed to daemon)
    budget.record(2000, 1000, 0.10, "orch-m")

    daemon_rows = store.get_daemon_usage()
    assert len(daemon_rows) == 1
    assert daemon_rows[0]["category"] == "kg"
    assert daemon_rows[0]["model"] == "daemon-m"
    assert daemon_rows[0]["tokens_in"] == 1000
    assert daemon_rows[0]["tokens_out"] == 500
    assert daemon_rows[0]["cost"] == pytest.approx(0.05)
    assert daemon_rows[0]["calls"] == 1
    # Global counters include both daemon KG ($0.05) and external ($0.10)
    assert store.get_counters()["cost"] == pytest.approx(0.15)


def test_analytics_cards_include_hover_descriptions_and_formulas(client):
    tc, store = client
    t1 = store.add_task("T1", "d", "code", 10, "verified", "o")
    t2 = store.add_task("T2", "d", "planner", 10, "failed", "o")
    store.record_global_usage(1000, 500, 0.05, "m1")
    store.record_task_usage(t1.id, "m1", 600, 300, 0.03)
    store.record_task_usage(t2.id, "m1", 200, 100, 0.01)
    store.record_daemon_usage("kg", "m1", 200, 100, 0.01)
    store.add_activity(t1.id, "skill", "loaded skill 'math-verifier' (400 chars)", detail="math-verifier")

    r = tc.get("/analytics")
    assert r.status_code == 200
    assert "data-tooltip=" in r.text
    assert "class='sw-help'" in r.text
    assert "sum(task_usage.cost for verified tasks) / len(verified tasks)" in r.text
    assert "verified / (verified + failed) * 100" in r.text
    assert "(verified with requeue_count = 0) / verified * 100" in r.text
    assert "daemon_cost / total_cost" in r.text
    assert "total_cost - task_cost - daemon_cost" in r.text























