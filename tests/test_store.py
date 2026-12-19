from __future__ import annotations

import pytest

from erebor.logging import AuditLog
from erebor.store.db import TaskStore


def test_task_lifecycle(tmp_path):
    audit = AuditLog(tmp_path / "audit.jsonl")
    store = TaskStore(tmp_path / "t.db", audit=audit)
    t = store.add_task("Title", "A research sub-task description.", "research", 5, "proposed", "ctl")
    assert t.state == "proposed"
    assert t.id is not None

    # invalid transition
    with pytest.raises(ValueError):
        store.transition(t.id, "running")

    # approve -> queued -> running -> completed -> verified
    store.transition(t.id, "queued", "orchestrator")
    store.transition(t.id, "running", "agent")
    store.set_result(t.id, "A detailed, verified research result text.")
    store.transition(t.id, "completed", "agent")
    store.transition(t.id, "verified", "orchestrator")
    assert store.get_task(t.id).state == "verified"

    # audit log written
    assert audit.path.exists()
    lines = audit.path.read_text().strip().splitlines()
    assert len(lines) >= 4


def test_requeue_only_for_completed_or_failed(tmp_path):
    store = TaskStore(tmp_path / "t.db")
    t = store.add_task("T", "desc", None, 0, "proposed", "o")
    store.transition(t.id, "queued", "o")
    store.transition(t.id, "running", "a")
    # completed -> queued is allowed (orchestrator-only path per spec)
    store.set_result(t.id, "some result")
    store.transition(t.id, "completed", "a")
    store.transition(t.id, "queued", "orchestrator")
    assert store.get_task(t.id).state == "queued"


def test_reset_stuck_running(tmp_path):
    audit = AuditLog(tmp_path / "audit.jsonl")
    store = TaskStore(tmp_path / "t.db", audit=audit)
    # a running task owned by a dead agent (expired lease)
    t1 = store.add_task("T1", "desc", None, 0, "queued", "o")
    store.claim_next("dead-agent", ttl_seconds=-5)  # lease already lapsed
    # a queued task that must be left alone
    t2 = store.add_task("T2", "desc", None, 0, "queued", "o")

    ids = store.reset_stuck_running()
    assert set(ids) == {t1.id}
    assert store.get_task(t1.id).state == "queued"
    assert store.get_task(t1.id).lease_owner is None
    assert store.get_task(t1.id).lease_until is None
    assert store.get_task(t2.id).state == "queued"  # untouched

    # a running task with a LIVE lease is also reset to queued on orchestrator restart
    store.claim_next("alive-agent", ttl_seconds=300)
    assert store.get_task(t1.id).state == "running"
    assert store.reset_stuck_running() == [t1.id]
    assert store.get_task(t1.id).state == "queued"
    assert store.get_task(t1.id).lease_owner is None
    assert store.get_task(t1.id).lease_until is None

    lines = audit.path.read_text().strip().splitlines()
    assert any("fresh-start reset" in line for line in lines)

    # idle -> returns empty
    assert store.reset_stuck_running() == []


def test_priority_ordering(tmp_path):
    store = TaskStore(tmp_path / "t.db")
    store.add_task("low", "d", None, 1, "queued", "o")
    store.add_task("high", "d", None, 50, "queued", "o")
    store.add_task("mid", "d", None, 10, "queued", "o")
    queued = store.get_tasks(["queued"])
    assert [t.title for t in queued] == ["high", "mid", "low"]


def test_counter(tmp_path):
    store = TaskStore(tmp_path / "t.db")
    store.bump_counter("tokens", 10)
    store.bump_counter("tokens", 5)
    assert store.get_counter("tokens") == 15


def test_activity_timeline(tmp_path):
    store = TaskStore(tmp_path / "t.db")
    t = store.add_task("T", "desc", None, 0, "queued", "o")
    a1 = store.add_activity(t.id, "claim", "claimed task")
    a2 = store.add_activity(t.id, "llm_start", "calling model")
    got = store.get_activity(t.id)
    assert len(got) == 2
    assert got[0]["stage"] == "claim"
    # after_id pagination
    assert len(store.get_activity(t.id, after_id=a1["id"])) == 1


def test_transcript(tmp_path):
    store = TaskStore(tmp_path / "t.db")
    t = store.add_task("T", "desc", None, 0, "queued", "o")
    store.append_transcript(t.id, "hello ")
    store.append_transcript(t.id, "world")
    assert store.full_transcript(t.id) == "hello world"
    rows = store.get_transcript(t.id)
    assert len(rows) == 2


def test_save_artefact(tmp_path):
    store = TaskStore(tmp_path / "t.db", audit=AuditLog(tmp_path / "audit.jsonl"))
    t = store.add_task("T", "desc", None, 0, "queued", "o")
    a = store.save_artefact(t.id, "result.md", "# result", "markdown", base_dir=str(tmp_path / "art"))
    assert a["name"] == "result.md"
    assert a["size"] == len("# result")
    # file written under base/task-<id>/
    f = tmp_path / "art" / f"task-{t.id}" / "result.md"
    assert f.is_file()
    assert f.read_text() == "# result"
    arts = store.get_artefacts(t.id)
    assert len(arts) == 1
    assert store.get_artefact(arts[0]["id"])["name"] == "result.md"


def test_get_completed_unverified(tmp_path):
    from datetime import datetime, timezone, timedelta

    store = TaskStore(tmp_path / "t.db")
    t = store.add_task("T", "desc", None, 0, "completed", "agent")
    store.set_result(t.id, "a sufficiently long result")
    # backdate the completion timestamp so it looks stale
    old = (datetime.now(timezone.utc) - timedelta(minutes=5)).isoformat()
    store._conn.execute("UPDATE tasks SET updated_at=? WHERE id=?", (old, t.id))
    store._conn.commit()

    # a fresh completed task should NOT be flagged
    tf = store.add_task("Fresh", "desc", None, 0, "completed", "agent")
    store.set_result(tf.id, "a sufficiently long result too")

    stale = store.get_completed_unverified(older_than_seconds=60)
    ids = {x.id for x in stale}
    assert t.id in ids
    assert tf.id not in ids


def test_claim_sets_lease_and_renew(tmp_path):
    store = TaskStore(tmp_path / "t.db")
    t = store.add_task("T", "desc", None, 0, "queued", "o")
    g, prior = store.claim_next("a1", ttl_seconds=5)
    assert g.id == t.id and g.state == "running" and g.lease_owner == "a1"
    assert prior == "queued"
    assert g.lease_until is not None
    # renew keeps the lease; wrong owner is rejected
    assert store.renew_lease(g.id, "a1", 10) is True
    assert store.renew_lease(g.id, "a2", 10) is False
    assert store.find_expired_running() == []


def test_expired_lease_is_adopted(tmp_path):
    store = TaskStore(tmp_path / "t.db")
    t = store.add_task("T", "desc", None, 0, "queued", "o")
    store.claim_next("a1", ttl_seconds=5)
    # simulate a1 crashing: lapse its lease with an aware past timestamp
    store._conn.execute("UPDATE tasks SET lease_until=? WHERE id=?", ("2000-01-01T00:00:00+00:00", t.id))
    store._conn.commit()
    g, prior = store.claim_next("a2", ttl_seconds=10)
    assert prior == "running"  # adopted a stuck running task
    assert g.id == t.id and g.lease_owner == "a2"


def test_release_task_requeues_and_clears_lease(tmp_path):
    store = TaskStore(tmp_path / "t.db")
    t = store.add_task("T", "desc", None, 0, "queued", "o")
    g, _ = store.claim_next("a1", ttl_seconds=5)
    store.release_task(g.id, actor="a1")
    rt = store.get_task(g.id)
    assert rt.state == "queued"
    assert rt.lease_owner is None and rt.lease_until is None


def test_lease_columns_migrated_on_existing_db(tmp_path):
    # simulate a pre-lease database (old schema without the new columns)
    import sqlite3

    old = tmp_path / "legacy.db"
    conn = sqlite3.connect(old)
    conn.execute(
        "CREATE TABLE tasks (id INTEGER PRIMARY KEY AUTOINCREMENT, title TEXT, description TEXT, "
        "result TEXT, required_agent_type TEXT, priority INTEGER DEFAULT 0, state TEXT DEFAULT 'proposed', "
        "created_by TEXT, created_at TEXT, updated_at TEXT)"
    )
    conn.commit()
    conn.close()

    store = TaskStore(old)  # _migrate() should add the lease columns
    cols = {r[1] for r in store._conn.execute("PRAGMA table_info(tasks)")}
    assert "lease_until" in cols and "lease_owner" in cols


def test_task_detail(tmp_path):
    store = TaskStore(tmp_path / "t.db", audit=AuditLog(tmp_path / "audit.jsonl"))
    t = store.add_task("T", "desc", None, 0, "queued", "o")
    store.add_activity(t.id, "claim", "x")
    store.append_transcript(t.id, "tok")
    store.save_artefact(t.id, "a.txt", "abc", "text", base_dir=str(tmp_path / "art"))
    d = store.task_detail(t.id)
    assert d is not None
    assert d["task"]["id"] == t.id
    assert len(d["activity"]) == 1
    assert len(d["transcript"]) == 1
    assert len(d["artefacts"]) == 1
    assert store.task_detail(99999) is None

def test_counters_persist_across_opens(tmp_path):
    store = TaskStore(tmp_path / "t.db")
    store.bump_counter("tokens_in", 100)
    store.bump_counter("tokens_in", 50)
    store.bump_counter("tokens_out", 20)
    del store
    store2 = TaskStore(tmp_path / "t.db")
    assert store2.get_counter("tokens_in") == 150
    assert store2.get_counters()["tokens_out"] == 20


def test_reset_expired_running_leaves_live_workers_alone(tmp_path):
    store = TaskStore(tmp_path / "t.db")
    t_live = store.add_task("Live", "desc", None, 10, "queued", "o")
    t_dead = store.add_task("Dead", "desc", None, 5, "queued", "o")
    store.claim_next("alive-agent", ttl_seconds=300)
    store.claim_next("dead-agent", ttl_seconds=-5)

    ids = store.reset_expired_running()
    assert ids == [t_dead.id]
    assert store.get_task(t_dead.id).state == "queued"
    assert store.get_task(t_live.id).state == "running"
    assert store.get_task(t_live.id).lease_owner == "alive-agent"


def test_task_dag_depth(tmp_path):
    store = TaskStore(tmp_path / "dag.db")
    r = store.add_task("Root", "d", None, 0, "queued", "o")
    c1 = store.add_task("C1", "d", None, 0, "queued", "o")
    c2 = store.add_task("C2", "d", None, 0, "queued", "o")
    store.add_dependencies(c1.id, [r.id])
    store.add_dependencies(c2.id, [c1.id])
    assert store.task_dag_depth(r.id) == 0
    assert store.task_dag_depth(c1.id) == 1
    assert store.task_dag_depth(c2.id) == 2


def test_agent_status_and_type_derived_from_leases(tmp_path):
    store = TaskStore(tmp_path / "t.db")
    store.register_agent("agent", "generic", workdir="/w/a", uid="u1")
    reg = store.register_agent("agent", "generic", workdir="/w/b", uid="u2")

    t = store.add_task("T", "a real description here", "code", 0, "queued", "o")
    store.claim_next(reg.uid, ttl_seconds=60)

    agents = {a.uid: a for a in store.get_agents()}
    assert agents["u2"].status == "working"
    assert agents["u2"].current_type == "code"
    assert agents["u1"].status == "idle"

    # finish the task -> same agent goes idle (derived; survives an idle agent)
    store.set_result(t.id, "a sufficiently long result text.")
    store.transition(t.id, "completed", "agent")
    after = {a.uid: a for a in store.get_agents()}
    assert after["u2"].status == "idle"


def test_verdict_history(tmp_path):
    store = TaskStore(tmp_path / "t.db")
    t = store.add_task("T", "desc", None, 0, "completed", "agent")
    store.add_verdict(t.id, "incomplete", "missing citations")
    store.add_verdict(t.id, "verified", "ok")

    verdicts = store.get_verdicts(t.id)
    assert [v["decision"] for v in verdicts] == ["incomplete", "verified"]
    assert verdicts[0]["note"] == "missing citations"

    # verdicts are part of the task detail
    d = store.task_detail(t.id)
    assert [v["decision"] for v in d["verdicts"]] == ["incomplete", "verified"]

    # verdicts survive a reopen
    del store
    store2 = TaskStore(tmp_path / "t.db")
    assert len(store2.get_verdicts(t.id)) == 2

    # deleting a task removes its verdicts
    nid = store2.add_task("X", "d", None, 0, "queued", "o")
    store2.add_verdict(nid.id, "requeued", "rework")
    store2.delete_task(nid.id)
    assert store2.get_verdicts(nid.id) == []


def test_followup_depth_and_resume_seeding(tmp_path):
    store = TaskStore(tmp_path / "t.db")
    p = store.add_task("Orig", "parent description", None, 0, "completed", "agent")
    store.set_result(p.id, "parent partial output that a follow-up should continue")

    fu = store.add_task("[incomplete] Orig", "REMAINING WORK", None, 0, "queued", "orchestrator", followup_of=p.id)
    assert fu.followup_of == p.id
    assert fu.followup_depth == 1
    # the follow-up is auto-seeded with the parent's partial result
    assert "parent partial output" in fu.resume_context

    fu2 = store.add_task("[incomplete] [incomplete] Orig", "REMAINING WORK", None, 0, "queued", "orchestrator", followup_of=fu.id)
    assert fu2.followup_depth == 2


def test_verified_can_be_requeued_for_dashboard(tmp_path):
    store = TaskStore(tmp_path / "t.db")
    t = store.add_task("T", "desc", None, 0, "verified", "agent")
    store.transition(t.id, "queued", "dashboard")
    assert store.get_task(t.id).state == "queued"


def test_incr_requeue_count(tmp_path):
    store = TaskStore(tmp_path / "t.db")
    t = store.add_task("T", "desc", None, 0, "queued", "agent")
    assert t.requeue_count == 0
    store.incr_requeue_count(t.id)
    store.incr_requeue_count(t.id)
    assert store.get_task(t.id).requeue_count == 2


def test_requeue_count_backfilled_from_verdicts(tmp_path):
    # Emulate a pre-migration DB: a task with "requeued" verdicts but no column yet.
    store = TaskStore(tmp_path / "t.db")
    t = store.add_task("T", "desc", None, 0, "queued", "agent")
    store.add_verdict(t.id, "requeued", "one")
    store.add_verdict(t.id, "requeued", "two")
    store._conn.execute("ALTER TABLE tasks DROP COLUMN requeue_count")
    store._conn.commit()
    del store
    store2 = TaskStore(tmp_path / "t.db")  # reopen triggers migration backfill
    assert store2.get_task(t.id).requeue_count == 2


def test_legacy_incomplete_migrated_to_queued(tmp_path):
    store = TaskStore(tmp_path / "t.db")
    t = store.add_task("T", "desc", None, 0, "queued", "agent")
    store._conn.execute("UPDATE tasks SET state='incomplete' WHERE id=?", (t.id,))
    store._conn.commit()
    del store
    store2 = TaskStore(tmp_path / "t.db")
    assert store2.get_task(t.id).state == "queued"


def test_give_up_requeued_over_cap(tmp_path):
    store = TaskStore(tmp_path / "t.db")
    over = store.add_task("Over", "desc", None, 0, "queued", "agent")
    store.incr_requeue_count(over.id)
    store.incr_requeue_count(over.id)
    store.incr_requeue_count(over.id)  # count 3 > cap 2
    running = store.add_task("Running", "desc", None, 0, "running", "agent")
    store.incr_requeue_count(running.id)
    store.incr_requeue_count(running.id)
    store.incr_requeue_count(running.id)  # orphaned running over-cap task is swept too
    at_cap = store.add_task("AtCap", "desc", None, 0, "queued", "agent")
    store.incr_requeue_count(at_cap.id)
    store.incr_requeue_count(at_cap.id)  # count 2 == cap 2 (final attempt, untouched)
    under = store.add_task("Under", "desc", None, 0, "queued", "agent")
    store.incr_requeue_count(under.id)  # count 1 < cap 2
    verified = store.add_task("Verified", "desc", None, 0, "verified", "agent")
    store.incr_requeue_count(verified.id)
    store.incr_requeue_count(verified.id)
    store.incr_requeue_count(verified.id)  # terminal: never swept

    n = store.give_up_requeued_over_cap(2)
    assert n == 2
    assert store.get_task(over.id).state == "failed"
    assert store.get_task(running.id).state == "failed"
    assert store.get_task(at_cap.id).state == "queued"
    assert store.get_task(under.id).state == "queued"
    assert store.get_task(verified.id).state == "verified"
    # a verdict explaining the give-up is recorded on each swept task
    for tid in (over.id, running.id):
        verdicts = store.get_verdicts(tid)
        assert any(v["decision"] == "failed" and "gave up" in v["note"] for v in verdicts)


def test_give_up_requeued_over_cap_unlimited_noop(tmp_path):
    store = TaskStore(tmp_path / "t.db")
    t = store.add_task("T", "desc", None, 0, "queued", "agent")
    store.incr_requeue_count(t.id)
    store.incr_requeue_count(t.id)
    store.incr_requeue_count(t.id)
    assert store.give_up_requeued_over_cap(0) == 0  # 0 = unlimited
    assert store.give_up_requeued_over_cap(-1) == 0
    assert store.get_task(t.id).state == "queued"


def test_migrate_backfills_followup_depth_from_title(tmp_path):
    store = TaskStore(tmp_path / "t.db")
    t = store.add_task("[incomplete] [incomplete] [incomplete] Foo", "desc", None, 0, "queued", "orchestrator")
    assert t.followup_depth == 0  # created without a structured link
    del store
    store2 = TaskStore(tmp_path / "t.db")  # reopen triggers migration backfill
    assert store2.get_task(t.id).followup_depth == 3


def test_dag_dependencies_gate_claiming(tmp_path):
    store = TaskStore(tmp_path / "t.db")
    parent = store.add_task("Parent", "desc", None, 0, "queued", "o")
    child = store.add_task("Child", "desc", None, 0, "queued", "o")
    store.add_dependencies(child.id, [parent.id])

    # child isn't ready until its parent is terminal
    assert store.get_dependencies(child.id) == [parent.id]
    assert not store.dependencies_satisfied(child.id)
    ready = {t.id for t in store.ready_queued()}
    assert parent.id in ready and child.id not in ready

    # parent completes + verified -> child becomes ready
    parent2, _ = store.claim_next("a1", ttl_seconds=10)
    store.set_result(parent2.id, "a sufficiently long result here for verification.")
    store.transition(parent2.id, "completed", "agent")
    store.transition(parent2.id, "verified", "orchestrator")
    assert store.dependencies_satisfied(child.id)
    assert child.id in {t.id for t in store.ready_queued()}


def test_dependencies_require_verified_parents(tmp_path):
    store = TaskStore(tmp_path / "t.db")
    parent = store.add_task("Parent", "desc", None, 0, "queued", "o")
    child = store.add_task("Child", "desc", None, 0, "queued", "o")
    store.add_dependencies(child.id, [parent.id])

    assert not store.dependencies_satisfied(child.id)
    assert child.id not in {t.id for t in store.ready_queued()}
    assert not store.unsatisfiable(child.id)

    # a completed parent (awaiting verification) does NOT unblock the child
    parent2, _ = store.claim_next("a1", ttl_seconds=10)
    store.set_result(parent2.id, "a sufficiently long result here for verification.")
    store.transition(parent2.id, "completed", "agent")
    assert not store.dependencies_satisfied(child.id)
    assert not store.unsatisfiable(child.id)

    # only a verified parent unblocks the child
    store.transition(parent.id, "verified", "orchestrator")
    assert store.dependencies_satisfied(child.id)
    assert child.id in {t.id for t in store.ready_queued()}
    assert not store.unsatisfiable(child.id)


def test_incomplete_or_removed_parent_never_unblocks(tmp_path):
    store = TaskStore(tmp_path / "t.db")
    for dead in ("removed", "failed"):
        parent = store.add_task(f"P-{dead}", "desc", None, 0, dead, "o")
        child = store.add_task(f"C-{dead}", "desc", None, 0, "queued", "o")
        store.add_dependencies(child.id, [parent.id])

        # a dead parent never unblocks: the child is not claimable and can never be.
        assert not store.dependencies_satisfied(child.id)
        assert store.unsatisfiable(child.id)
        assert child.id not in {t.id for t in store.ready_queued()}
        # no cascade: the child stays queued (blocked forever), not auto-marked failed
        assert store.get_task(child.id).state == "queued"


def test_recover_blocked_requeues_transient_failures(tmp_path):
    store = TaskStore(tmp_path / "t.db")
    transient = store.add_task("Transient", "desc", None, 0, "failed", "agent")
    store.incr_requeue_count(transient.id)  # rc=1 < cap 3 -> retry
    gave_up = store.add_task("GaveUp", "desc", None, 0, "failed", "o")
    store.incr_requeue_count(gave_up.id)  # rc=1 but superseded by a follow-up below
    superseded = store.add_task("[incomplete] GaveUp", "desc", None, 0, "queued", "o", followup_of=gave_up.id)
    assert store.get_followups(gave_up.id) == [superseded.id]

    rec = store.recover_blocked_tasks(max_requeues=3)

    # transient failure (no follow-up, under cap) -> requeued
    assert transient.id in rec["requeued"]
    assert store.get_task(transient.id).state == "queued"
    # superseded original keeps its work in the follow-up -> stays failed
    assert gave_up.id not in rec["requeued"]
    assert store.get_task(gave_up.id).state == "failed"


def test_recover_blocked_keeps_gave_up_over_cap(tmp_path):
    store = TaskStore(tmp_path / "t.db")
    gave_up = store.add_task("GaveUp", "desc", None, 0, "failed", "o")
    store.incr_requeue_count(gave_up.id)
    store.incr_requeue_count(gave_up.id)
    store.incr_requeue_count(gave_up.id)  # rc=3 >= cap 3 -> genuinely gave up
    rec = store.recover_blocked_tasks(max_requeues=3)
    assert gave_up.id not in rec["requeued"]
    assert store.get_task(gave_up.id).state == "failed"


def test_recover_blocked_cascades_unsatisfiable_descendants(tmp_path):
    store = TaskStore(tmp_path / "t.db")
    # a genuinely gave-up parent (over cap) permanently blocks its subtree
    dead = store.add_task("Dead", "desc", None, 0, "failed", "o")
    for _ in range(3):
        store.incr_requeue_count(dead.id)
    child = store.add_task("Child", "desc", None, 0, "queued", "o")
    store.add_dependencies(child.id, [dead.id])
    grandchild = store.add_task("Grandchild", "desc", None, 0, "queued", "o")
    store.add_dependencies(grandchild.id, [child.id])

    rec = store.recover_blocked_tasks(max_requeues=3)

    # the blocked child and grandchild cascade to failed (fixed point)
    assert child.id in rec["cascaded"]
    assert grandchild.id in rec["cascaded"]
    assert store.get_task(child.id).state == "failed"
    assert store.get_task(grandchild.id).state == "failed"
    # the dead root stays failed, and nothing claimable remains in that subtree
    assert not store.ready_queued()


def test_recover_blocked_self_heals_satisfied_subtree(tmp_path):
    store = TaskStore(tmp_path / "t.db")
    # transient parent (rc < cap) is requeued, so a non-dead child becomes claimable, not cascaded
    transient = store.add_task("Transient", "desc", None, 0, "failed", "agent")
    store.incr_requeue_count(transient.id)  # rc=1 < cap 3
    child = store.add_task("Child", "desc", None, 0, "queued", "o")
    store.add_dependencies(child.id, [transient.id])

    rec = store.recover_blocked_tasks(max_requeues=3)

    assert transient.id in rec["requeued"]
    assert store.get_task(transient.id).state == "queued"
    # once requeued, the parent is a live queued task again -> child unblock remains queued (not cascaded)
    assert child.id not in rec["cascaded"]
    assert store.get_task(child.id).state == "queued"
    # the requeued parent is claimable, unblocking the child eventually
    assert transient.id in {t.id for t in store.ready_queued()}


def test_get_followups(tmp_path):
    store = TaskStore(tmp_path / "t.db")
    orig = store.add_task("Orig", "d", None, 0, "failed", "o")
    f1 = store.add_task("[incomplete] Orig", "d", None, 0, "queued", "orchestrator", followup_of=orig.id)
    f2 = store.add_task("[incomplete] [incomplete] Orig", "d", None, 0, "queued", "orchestrator", followup_of=f1.id)

    assert store.get_followups(orig.id) == [f1.id]
    assert store.get_followups(f1.id) == [f2.id]
    assert store.get_followups(f2.id) == []


def test_unsatisfiable_when_parent_deleted(tmp_path):
    store = TaskStore(tmp_path / "t.db")
    parent = store.add_task("P", "desc", None, 0, "queued", "o")
    child = store.add_task("C", "desc", None, 0, "queued", "o")
    store.add_dependencies(child.id, [parent.id])
    store.delete_task(parent.id)  # parent row gone, dependency row remains
    assert not store.dependencies_satisfied(child.id)
    assert store.unsatisfiable(child.id)


def test_get_dependents_and_replace_dependency_parent(tmp_path):
    store = TaskStore(tmp_path / "t.db")
    a = store.add_task("A", "d", None, 0, "queued", "o")
    b = store.add_task("B", "d", None, 0, "queued", "o")
    c = store.add_task("C", "d", None, 0, "queued", "o")
    d = store.add_task("D", "d", None, 0, "queued", "o")
    store.add_dependencies(b.id, [a.id])
    store.add_dependencies(c.id, [a.id])
    assert set(store.get_dependents(a.id)) == {b.id, c.id}

    # swap B's parent A -> {D}; C still depends on A
    store.replace_dependency_parent(b.id, [a.id], [d.id])
    assert store.get_dependencies(b.id) == [d.id]
    assert store.get_dependents(a.id) == [c.id]

    # self-refs and duplicates are ignored
    store.replace_dependency_parent(c.id, [a.id], [c.id, d.id, d.id])
    assert store.get_dependencies(c.id) == [d.id]


def test_dependency_self_ref_ignored(tmp_path):
    store = TaskStore(tmp_path / "t.db")
    t = store.add_task("T", "desc", None, 0, "queued", "o")
    store.add_dependencies(t.id, [t.id])  # a task cannot depend on itself
    assert store.dependencies_satisfied(t.id)


def test_agent_identity_reused_across_restart(tmp_path):
    store = TaskStore(tmp_path / "t.db")

    # fresh agent in a run directory
    wd = str(tmp_path / "work/alice")
    a1 = store.register_agent("agent", "generic", workdir=wd, uid="uid-111", hostname="h")
    a2 = store.register_agent("agent", "generic", workdir=wd, uid="uid-111", hostname="h")

    # restarting from the same directory (same uid) reuses the numeric id
    assert a2.id == a1.id
    assert a2.workdir == wd
    assert len(store.get_agents()) == 1

    # a second workdir gets a distinct id
    a3 = store.register_agent("agent", "generic", workdir=str(tmp_path / "work/bob"), uid="uid-222", hostname="h")
    assert a3.id != a1.id
    assert len(store.get_agents()) == 2

    # legacy agent (no uid) re-keyed by non-empty workdir also reuses its id
    a4 = store.register_agent("agent", "generic", workdir=wd, hostname="h")
    assert a4.id == a1.id


def test_orchestrator_heartbeat_and_activity_dedupe(tmp_path):
    from datetime import datetime, timedelta, timezone

    store = TaskStore(tmp_path / "t.db")
    uid = "orch-1"
    store.register_agent("orchestrator", "orchestrator", pid=42, workdir="/tmp", hostname="h", uid=uid)

    store.orchestrator_heartbeat(uid, "connected", "orchestrator connected")
    store.orchestrator_heartbeat(uid, "active", "orchestrator running")
    store.orchestrator_heartbeat(uid, "active", "orchestrator running")  # dedupe: no extra line
    store.orchestrator_heartbeat(uid, "verifying", "verifying task #7", "some title")

    o = store.get_orchestrator()
    assert o is not None
    assert o["status"] == "active"
    assert o["status_message"] == "verifying task #7"
    assert o["last_seen"]
    messages = [a["message"] for a in store.get_orchestrator_activity()]
    assert messages == ["orchestrator connected", "orchestrator running", "verifying task #7"]

    # stale detection: a heartbeat older than the threshold flags the orchestrator as stuck
    old = (datetime.now(timezone.utc) - timedelta(seconds=120)).isoformat()
    store._conn.execute("UPDATE agents SET last_seen=? WHERE uid=?", (old, uid))
    store._conn.commit()
    stale = store.get_orchestrator(stale_seconds=60)
    assert stale["status"] == "stale"
    # a generous threshold keeps it active again
    assert store.get_orchestrator(stale_seconds=300)["status"] == "active"


def test_delete_task_cleans_up_usage_and_dependencies(tmp_path):
    store = TaskStore(tmp_path / "t.db")
    p = store.add_task("Parent", "d", None, 0, "queued", "o")
    c = store.add_task("Child", "d", None, 0, "queued", "o")
    store.add_dependencies(c.id, [p.id])
    store.record_task_usage(c.id, "m", 10, 5, 0.01)

    assert store.get_dependencies(c.id) == [p.id]
    assert len(store.get_task_usage(c.id)) == 1

    store.delete_task(c.id)
    assert store.get_dependencies(c.id) == []
    assert store.get_task_usage(c.id) == []


def test_store_reusable_helpers_start_run_report_and_usage(tmp_path):
    store = TaskStore(tmp_path / "t.db")

    # start_run with if_not_running guard
    started1, rs1 = store.start_run("Question 1", if_not_running=True)
    assert started1 is True
    assert rs1.status == "running"
    assert rs1.question == "Question 1"
    started2, rs2 = store.start_run("Question 2", if_not_running=True)
    assert started2 is False
    assert rs2.question == "Question 1"

    # record_global_usage and get_model_usage
    store.record_global_usage(100, 40, 0.05, "m-alpha")
    store.record_global_usage(50, 10, 0.02, "m-alpha")
    store.record_global_usage(200, 80, 0.10, "m-beta")
    model_usage = store.get_model_usage()
    assert model_usage["m-alpha"]["tokens_in"] == 150
    assert model_usage["m-alpha"]["tokens_out"] == 50
    assert abs(model_usage["m-alpha"]["cost"] - 0.07) < 1e-9
    assert model_usage["m-beta"]["tokens_in"] == 200

    # finalize_report and Task.to_dict
    t1 = store.add_task("Low", "desc1", None, 10, "verified", "o")
    store.set_result(t1.id, "res1")
    t2 = store.add_task("High", "desc2", None, 50, "verified", "o")
    store.set_result(t2.id, "res2")
    assert t1.to_dict()["title"] == "Low"
    rs_final, count = store.finalize_report()
    assert count == 2
    assert rs_final.status == "answered"
    assert rs_final.final_report is not None
    assert rs_final.final_report.index("## High") < rs_final.final_report.index("## Low")


def test_claim_next_filters_by_types_and_difficulties(tmp_path):
    store = TaskStore(tmp_path / "filter.db")
    t_res_easy = store.add_task("Lit", "d", "research", 50, "queued", "o", difficulty="easy")
    t_code_hard = store.add_task("Bench", "d", "code", 100, "queued", "o", difficulty="hard")
    t_plan_med = store.add_task("Proof", "d", "planner", 80, "queued", "o", difficulty="medium")

    # Worker restricted to research/reviewer only claims t_res_easy despite lower priority
    got1 = store.claim_next("w-laptop", allowed_types=["research", "reviewer"])
    assert got1 is not None and got1[0].id == t_res_easy.id

    # Worker restricted to easy/medium only claims t_plan_med (skips higher-priority hard task)
    got2 = store.claim_next("w-local", allowed_difficulties=["easy", "medium"])
    assert got2 is not None and got2[0].id == t_plan_med.id

    # Worker restricted to research + hard finds nothing left
    assert store.claim_next("w-none", allowed_types=["research"], allowed_difficulties=["hard"]) is None

    # Worker restricted to code + hard claims t_code_hard
    got3 = store.claim_next("w-gpu", allowed_types=["code"], allowed_difficulties=["hard"])
    assert got3 is not None and got3[0].id == t_code_hard.id


def test_store_phase1_regressions(tmp_path):
    import pytest

    store = TaskStore(tmp_path / "reg.db")

    # add_task raises ValueError (not AssertionError) on invalid state
    with pytest.raises(ValueError, match="invalid state"):
        store.add_task("Bad", "d", state="not_a_state")

    # get_tasks accepts a single-use generator
    t1 = store.add_task("Q1", "d", state="queued")
    t2 = store.add_task("R1", "d", state="running")
    got = store.get_tasks(s for s in ("queued", "running"))
    assert {t.id for t in got} == {t1.id, t2.id}

    # submit_result is atomic: rejects non-running task without overwriting result
    store.set_result(t1.id, "original")
    with pytest.raises(ValueError, match="invalid transition"):
        store.submit_result(t1.id, "overwritten", actor="agent")
    assert store.get_task(t1.id).result == "original"
    assert store.get_task(t1.id).state == "queued"

    # submit_result succeeds on running task
    done = store.submit_result(t2.id, "final answer", actor="agent")
    assert done is not None and done.state == "completed" and done.result == "final answer"

    # delete_task cleans up KG nodes/edges sourced from that task
    store.ingest_kg_payload(
        t2.id,
        {
            "nodes": [{"name": "Alpha", "kind": "Symbol", "summary": "s"}],
            "edges": [],
        },
    )
    assert store.kg_stats()["nodes"] == 1
    store.delete_task(t2.id)
    assert store.kg_stats()["nodes"] == 0


def test_daemon_usage_recording_and_aggregation(tmp_path):
    store = TaskStore(tmp_path / "daemon_usage.db")
    assert store.get_daemon_usage() == []
    assert store.get_daemon_usage_by_category() == []

    store.record_daemon_usage("kg", "gpt-4o-mini", 1000, 200, 0.015)
    store.record_daemon_usage("kg", "gpt-4o-mini", 500, 100, 0.005)
    store.record_daemon_usage("paper", "gpt-4o", 4000, 1500, 0.08)
    store.record_daemon_usage("embeddings", "text-embedding-3-small", 2000, 0, 0.002)

    rows = store.get_daemon_usage()
    assert len(rows) == 3
    # Sorted by cost descending
    assert rows[0]["category"] == "paper"
    assert rows[0]["model"] == "gpt-4o"
    assert rows[0]["calls"] == 1
    assert rows[0]["cost"] == pytest.approx(0.08)

    assert rows[1]["category"] == "kg"
    assert rows[1]["calls"] == 2
    assert rows[1]["tokens_in"] == 1500
    assert rows[1]["tokens_out"] == 300
    assert rows[1]["cost"] == pytest.approx(0.02)

    assert rows[2]["category"] == "embeddings"
    assert rows[2]["calls"] == 1
    assert rows[2]["tokens_in"] == 2000
    assert rows[2]["tokens_out"] == 0
    assert rows[2]["cost"] == pytest.approx(0.002)

    # Category aggregation sums across models
    store.record_daemon_usage("kg", "gpt-4o", 1000, 500, 0.05)
    by_cat = {r["category"]: r for r in store.get_daemon_usage_by_category()}
    assert by_cat["kg"]["calls"] == 3
    assert by_cat["kg"]["tokens_in"] == 2500
    assert by_cat["kg"]["tokens_out"] == 800
    assert by_cat["kg"]["cost"] == pytest.approx(0.07)





