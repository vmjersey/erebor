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
    import pytest

    d = _daemon(tmp_path)
    prob = tmp_path / "problem.toml"
    prob.write_text("[x]\n")
    with pytest.raises(ValueError, match="missing required root-level key 'question'"):
        d.load_problem(str(prob))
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

    d.cfg.max_requeues = 2
    n = d._sweep_over_requeued()
    assert n == 2
    assert d.store.get_task(over.id).state == "failed"
    assert d.store.get_task(orphaned.id).state == "failed"
    assert d.store.get_task(at_cap.id).state == "queued"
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
    assert d.kg_llm is d.llm
    assert d.budget is not None


def test_daemon_uses_dedicated_kg_llm_and_tracks_spend(tmp_path):
    from types import SimpleNamespace
    import json
    from erebor.config import EreborConfig, LLMConfig

    cfg = EreborConfig(
        sqlite_path=str(tmp_path / "kg.db"),
        vector_db_path=str(tmp_path / "vs"),
        llm=LLMConfig(api_key="base-key", model="paper-model"),
        kg_llm=LLMConfig(api_key="base-key", model="kg-dedicated-model", temperature=0.0, max_output_tokens=16384),
        pricing={"kg-dedicated-model": (0.10, 0.20), "paper-model": (1.0, 2.0)},
    )
    d = Daemon(cfg)
    assert d.llm is not None and d.kg_llm is not None and d.kg_llm is not d.llm
    assert d.kg_llm.config.model == "kg-dedicated-model"
    assert d.server.kg_llm is d.kg_llm

    fake_resp = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content='{"nodes":[{"name":"K1","kind":"Symbol","summary":"s"}],"edges":[]}',
                    tool_calls=None,
                ),
                finish_reason="stop",
            )
        ],
        usage=SimpleNamespace(prompt_tokens=2000, completion_tokens=500, cost=0.012),
    )
    d.kg_llm._client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: fake_resp))
    )
    d.llm._client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: (_ for _ in ()).throw(AssertionError("should use kg_llm"))))
    )

    t = d.store.add_task("T1", "desc", "research", 0, "verified", "o")
    d.store.set_result(t.id, "result text")
    d.server._index_verified_task(t.id, d.store.get_task(t.id))

    usage_res = json.loads(d.server.server._resource_manager._resources["erebor://usage"].fn())
    assert usage_res["cost"] == pytest.approx(0.012)
    assert any(m["model"] == "kg-dedicated-model" for m in usage_res["by_model"])
    assert len(usage_res["by_daemon"]) == 1
    assert usage_res["by_daemon"][0]["category"] == "kg"
    assert usage_res["by_daemon"][0]["model"] == "kg-dedicated-model"
    assert usage_res["by_daemon"][0]["cost"] == pytest.approx(0.012)