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