from __future__ import annotations

import pytest

from swarm.daemon import Daemon
from swarm.logging import AuditLog
from swarm.store.db import TaskStore


def _daemon(tmp_path):
    from swarm.config import SwarmConfig

    cfg = SwarmConfig(sqlite_path=str(tmp_path / "t.db"), vector_db_path=str(tmp_path / "vs"))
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