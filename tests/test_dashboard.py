from __future__ import annotations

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
