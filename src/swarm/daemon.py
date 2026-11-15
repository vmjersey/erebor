"""The Swarm daemon: owns the store/vectors/budget and runs the MCP server and dashboard
in one process. The orchestrator runs as a separate process (swarm-orchestrator).
"""
from __future__ import annotations

import threading

from .config import SwarmConfig
from .dashboard.app import build_app
from .llm import Budget, ModelUsage
from .logging import AuditLog, console, get_logger, setup_logging
from .mcp_server import SwarmServer
from .store.db import TaskStore
from .store.vectors import VectorStore

log = get_logger()


class Daemon:
    def __init__(self, cfg: SwarmConfig) -> None:
        self.cfg = cfg
        setup_logging(cfg.logging.file, cfg.logging.level)
        self.audit = AuditLog(cfg.logging.audit_path)
        self.store = TaskStore(cfg.sqlite_path, audit=self.audit)
        self.vectors = VectorStore(cfg.vector_db_path, cfg.embeddings) if cfg.embeddings.api_key else VectorStore(cfg.vector_db_path)
        # Persist usage/cost in the store's counters so they survive a daemon restart.
        saved = self.store.get_counters()
        self.budget = Budget(caps=cfg.budget, pricing=cfg.pricing)
        self.budget.tokens_in = int(saved.get("tokens_in", 0))
        self.budget.tokens_out = int(saved.get("tokens_out", 0))
        self.budget.cost = float(saved.get("cost", 0.0)) or 0.0
        # Restore the persisted per-model breakdown (keys: tokens_in.<model> etc.)
        for key, val in saved.items():
            if key.startswith(("tokens_in.", "tokens_out.", "cost.")):
                model = key.split(".", 1)[1]
                mu = self.budget.by_model.setdefault(model, ModelUsage())
                if key.startswith("tokens_in."):
                    mu.tokens_in = int(val)
                elif key.startswith("tokens_out."):
                    mu.tokens_out = int(val)
                else:
                    mu.cost = float(val) or 0.0

        def _persist(inp: int, out: int, cost: float, model: str) -> None:
            self.store.bump_counter("tokens_in", inp)
            self.store.bump_counter("tokens_out", out)
            self.store.bump_counter("cost", cost)
            self.store.bump_counter(f"tokens_in.{model}", inp)
            self.store.bump_counter(f"tokens_out.{model}", out)
            self.store.bump_counter(f"cost.{model}", cost)

        self.budget.on_record = _persist
        self.server = SwarmServer(
            self.store, self.vectors, self.budget,
            artefacts_path=cfg.artefacts_path,
            lease_ttl_seconds=cfg.lease_ttl_seconds,
        )

    def load_problem(self, problem_path: str) -> bool:
        """Arm the run from a problem.toml (the folded 'submit'). Server stays server-only."""
        from .config import load_problem

        problem = load_problem(problem_path)
        if not problem.question.strip():
            log.warning("problem.toml has an empty question; ignoring")
            return False

        rs = self.store.get_run()
        if rs.status == "running":
            log.warning("a run is already running; not re-arming from %s", problem_path)
            return False

        from datetime import datetime, timezone

        rs.question = problem.question
        rs.status = "running"
        rs.started_at = rs.started_at or datetime.now(timezone.utc).isoformat()
        self.store.set_run(rs)
        # No task is created here: the orchestrator decomposes the question into sub-tasks.
        console(f"run armed from {problem_path}: {problem.question!r} (orchestrator will decompose it)")
        log.info("run started from %s: %s", problem_path, problem.question)
        return True

    def _run_mcp(self) -> None:
        console(f"swarm-daemon: MCP server on http://{self.cfg.mcp.host}:{self.cfg.mcp.port}/mcp")
        log.info("MCP streamable HTTP on %s:%s", self.cfg.mcp.host, self.cfg.mcp.port)

        def _serve() -> None:
            import asyncio

            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            loop.run_until_complete(
                self.server.server.run_streamable_http_async(
                    host=self.cfg.mcp.host, port=self.cfg.mcp.port, streamable_http_path="/mcp"
                )
            )

        threading.Thread(target=_serve, daemon=True).start()

    def _run_dashboard(self) -> None:
        import uvicorn

        app = build_app(self.store, self.vectors, self.budget, artefacts_path=self.cfg.artefacts_path, orchestrator_stale_seconds=float(self.cfg.orchestrator_stale_seconds or 60.0))
        console(f"swarm-daemon: dashboard on http://{self.cfg.dashboard.host}:{self.cfg.dashboard.port}")
        log.info("dashboard on %s:%s", self.cfg.dashboard.host, self.cfg.dashboard.port)
        uvicorn.run(app, host=self.cfg.dashboard.host, port=self.cfg.dashboard.port, log_level="warning")

    def _sweep_over_requeued(self) -> int:
        """Startup recovery of the queue before any agent can claim work.

        - Give up on tasks whose requeue tally exceeds max_requeues.
        - Re-queue any stale `incomplete` marker left by a crash (their work is unfinished;
          failing them would poison their dependents).
        - Requeue transient failed tasks (e.g. LLM-connectivity blips) and cascade-fail any
          queued task that is now permanently blocked by a truly gave-up parent, so a
          deadlocked graph can finish instead of freezing.
        """
        n = self.store.give_up_requeued_over_cap(int(self.cfg.max_requeues or 0))
        if n:
            console(f"swarm-daemon: gave up on {n} task(s) over the requeue cap ({self.cfg.max_requeues})")
            log.warning("startup sweep: %s queued task(s) over requeue cap marked failed", n)
        resolved = self.store.resolve_stale_incomplete()
        if resolved:
            console(f"swarm-daemon: requeued {resolved} stale incomplete task(s)")
            log.warning("startup sweep: %s stale incomplete task(s) requeued", resolved)
        rec = self.store.recover_blocked_tasks(int(self.cfg.max_requeues or 0))
        if rec["requeued"]:
            console(f"swarm-daemon: requeued {len(rec['requeued'])} transient failed task(s)")
            log.warning("startup sweep: requeued %s transiently-failed tasks", len(rec["requeued"]))
        if rec["cascaded"]:
            console(f"swarm-daemon: cascade-failed {len(rec['cascaded'])} task(s) blocked behind a dead parent")
            log.warning("startup sweep: cascade-failed %s blocked tasks", len(rec["cascaded"]))
        return n + resolved + len(rec["requeued"]) + len(rec["cascaded"])

    def run(self) -> None:
        # Give up on over-requeued queued tasks before anything can claim them.
        self._sweep_over_requeued()

        # MCP server runs in its own thread's event loop.
        mcp_thread = threading.Thread(target=self._run_mcp, daemon=True)
        mcp_thread.start()

        # Dashboard runs in its own thread and blocks until exit; park the main thread on it.
        dash_thread = threading.Thread(target=self._run_dashboard, daemon=True)
        dash_thread.start()
        while dash_thread.is_alive():
            try:
                _sleep(1.0)
            except Exception:  # noqa: BLE001
                break


def _sleep(delay: float) -> None:
    # noinspection PyUnresolvedReferences
    import time

    time.sleep(delay)