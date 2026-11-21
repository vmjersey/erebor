from __future__ import annotations

import pytest

from erebor.daemon import Daemon
from erebor.logging import AuditLog
from erebor.store.db import TaskStore


def _daemon(tmp_path):
    from erebor.config import EreborConfig

    cfg = EreborConfig(sqlite_path=str(tmp_path / "t.db"), vector_db_path=str(tmp_path / "vs"))
    d = Daemon(cfg)
    # give a fresh store/audit isolated in tmp (Daemon already builds them from cfg)
    d.store = TaskStore(tmp_path / "t.db", audit=AuditLog(tmp_path / "audit.jsonl"))
    return d


def test_load_problem_arms_run(tmp_path):
    d = _daemon(tmp_path)
    prob = tmp_path / "problem.toml"
    prob.write_text('question = "Is GNN the right tool for tabular data?"\n')

    assert d.load_problem(str(prob)) is True

    rs = d.store.get_run()
    assert rs.status == "running"
    assert rs.question == "Is GNN the right tool for tabular data?"
    assert rs.started_at is not None

    # the daemon arms the run but leaves task creation to the orchestrator
    assert d.store.get_tasks(["proposed"]) == []


def test_load_problem_skips_when_running(tmp_path, capsys):
    d = _daemon(tmp_path)
    prob = tmp_path / "problem.toml"
    prob.write_text('question = "First question"\n')
    assert d.load_problem(str(prob)) is True

    # already running now -> second load ignored
    prob.write_text('question = "Second question"\n')
    assert d.load_problem(str(prob)) is False
    assert d.store.get_run().question == "First question"
    assert d.store.get_tasks(["proposed"]) == []


def test_load_problem_empty_question(tmp_path):
    d = _daemon(tmp_path)
    prob = tmp_path / "problem.toml"
    prob.write_text("[x]\n")
    assert d.load_problem(str(prob)) is False
    assert d.store.get_run().question == ""


def test_startup_sweep_marks_over_requeued_failed(tmp_path):
    d = _daemon(tmp_path)
    over = d.store.add_task("Over", "desc", None, 0, "queued", "agent")
    d.store.incr_requeue_count(over.id)
    d.store.incr_requeue_count(over.id)
    d.store.incr_requeue_count(over.id)  # count 3 > cap 2
    orphaned = d.store.add_task("Orphaned", "desc", None, 0, "running", "agent")
    d.store.incr_requeue_count(orphaned.id)
    d.store.incr_requeue_count(orphaned.id)
    d.store.incr_requeue_count(orphaned.id)  # running over-cap task is swept at startup too
    at_cap = d.store.add_task("AtCap", "desc", None, 0, "queued", "agent")
    d.store.incr_requeue_count(at_cap.id)
    d.store.incr_requeue_count(at_cap.id)  # count 2 == cap 2 (final attempt, untouched)
    stale = d.store.add_task("Stale", "desc", None, 0, "incomplete", "orchestrator")  # stale marker resolves back to queued

    d.cfg.max_requeues = 2
    n = d._sweep_over_requeued()
    assert n == 3
    assert d.store.get_task(over.id).state == "failed"
    assert d.store.get_task(orphaned.id).state == "failed"
    assert d.store.get_task(at_cap.id).state == "queued"
    assert d.store.get_task(stale.id).state == "queued"  # stale incomplete -> requeued (work is unfinished)
    # swept tasks are terminal and never claimable
    assert over.id not in {t.id for t in d.store.ready_queued()}
    assert orphaned.id not in {t.id for t in d.store.ready_queued()}
    # unlimited (max_requeues=0): nothing is "gave up", so over/orphaned transient failures requeue
    d.cfg.max_requeues = 0
    assert d._sweep_over_requeued() == 2
    assert d.store.get_task(over.id).state == "queued"
    assert d.store.get_task(orphaned.id).state == "queued"


def test_run_sweeps_over_requeued_on_startup(tmp_path):
    d = _daemon(tmp_path)
    over = d.store.add_task("Over", "desc", None, 0, "queued", "agent")
    d.store.incr_requeue_count(over.id)
    d.store.incr_requeue_count(over.id)
    d.store.incr_requeue_count(over.id)  # count 3 > cap 2
    d.cfg.max_requeues = 2

    # Patch the blocking server/dashboard loops out so run() exits after the sweep.
    d._run_mcp = lambda: None
    d._run_dashboard = lambda: None
    d.run()


def test_daemon_inits_llm_when_api_key_set(tmp_path):
    from erebor.config import EreborConfig, LLMConfig

    cfg = EreborConfig(
        sqlite_path=str(tmp_path / "t.db"),
        vector_db_path=str(tmp_path / "vs"),
        llm=LLMConfig(api_key="test-key", model="gpt-4o-mini"),
    )
    d = Daemon(cfg)
    assert d.llm is not None
    assert d.budget is not None