from __future__ import annotations

import re
from datetime import datetime, timezone, timedelta

import pytest
from fastapi.testclient import TestClient

from swarm.dashboard.app import build_app
from swarm.llm import Budget
from swarm.store.db import TaskStore
from swarm.store.vectors import VectorStore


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
    assert ">1000</td>" in r.text  # total row
    assert "By model" in r.text
    assert "deepseek/deepseek-flash" in r.text
    assert "other/model" in r.text
    assert "700" in r.text
    assert "0.0080" in r.text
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

    r = tc.get("/")
    assert r.status_code == 200
    assert "Waiting" in r.text
    # 2 ready queued tasks are "waiting", 1 queued task is "blocked"
    m = re.search(r"sw-stat-label'>Waiting</span><span class='sw-stat-value [a-z]*'>(\d+)</span>", r.text)
    assert m and m.group(1) == "2"
    m = re.search(r"sw-stat-label'>Blocked</span><span class='sw-stat-value [a-z]*'>(\d+)</span>", r.text)
    assert m and m.group(1) == "1"


def test_queue_marks_blocked_forever_with_dead_parent(client):
    tc, store = client
    parent = store.add_task("DeadParent", "desc", None, 0, "incomplete", "orchestrator")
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
