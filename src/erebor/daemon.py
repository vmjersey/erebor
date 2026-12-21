"""The Erebor daemon: owns the store/vectors/budget and runs the MCP server and dashboard
in one process. The orchestrator runs as a separate process (erebor-orchestrator).
"""
from __future__ import annotations

import threading
import time

from .config import EreborConfig, load_problem
from .dashboard.app import build_app
from .llm import Budget, LLMClient, ModelUsage, TaggedBudget
from .logging import AuditLog, console, get_logger, setup_logging
from .mcp_server import EreborServer
from .store.db import TaskStore
from .store.vectors import VectorStore

log = get_logger()


class Daemon:
    def __init__(self, cfg: EreborConfig) -> None:
        self.cfg = cfg
        setup_logging(cfg.logging.file, cfg.logging.level)
        self.audit = AuditLog(cfg.logging.audit_path)
        self.store = TaskStore(cfg.sqlite_path, audit=self.audit)
        # Persist usage/cost in the store's counters so they survive a daemon restart.
        saved = self.store.get_counters()
        self.budget = Budget(caps=cfg.budget, pricing=cfg.pricing)
        self.budget.tokens_in = int(saved.get("tokens_in", 0))
        self.budget.tokens_out = int(saved.get("tokens_out", 0))
        self.budget.cost = float(saved.get("cost", 0.0)) or 0.0
        for model, mu_dict in self.store.get_model_usage().items():
            self.budget.by_model[model] = ModelUsage(
                tokens_in=int(mu_dict.get("tokens_in", 0)),
                tokens_out=int(mu_dict.get("tokens_out", 0)),
                cost=float(mu_dict.get("cost", 0.0)) or 0.0,
            )

        self.budget.on_record = lambda inp, out, cost, model: self.store.record_global_usage(inp, out, cost, model)
        embeddings_budget = TaggedBudget(
            self.budget,
            lambda inp, out, cost, model: self.store.record_daemon_usage("embeddings", model, inp, out, cost),
        )
        self.vectors = VectorStore(
            cfg.vector_db_path,
            cfg.embeddings if cfg.embeddings.api_key else None,
            chunk_chars=cfg.vector_chunk_chars,
            chunk_overlap=cfg.vector_chunk_overlap,
            max_distance=cfg.vector_max_distance,
            budget=embeddings_budget,
        )
        self.llm = LLMClient(cfg.llm, self.budget) if cfg.llm.api_key else None
        self.kg_llm = (
            LLMClient(cfg.kg_llm, self.budget)
            if (cfg.kg_llm is not None and cfg.kg_llm.api_key)
            else self.llm
        )
        self.server = EreborServer(
            self.store, self.vectors, self.budget,
            artefacts_path=cfg.artefacts_path,
            lease_ttl_seconds=cfg.lease_ttl_seconds,
            llm=self.llm,
            kg_llm=self.kg_llm,
            podman=cfg.podman,
            max_requeues=cfg.max_requeues,
            api_key=cfg.mcp.api_key,
            paper_max_turns=cfg.paper.max_turns,
            paper=cfg.paper,
        )

    def load_problem(self, problem_path: str) -> bool:
        """Arm the run from a problem.toml (the folded 'submit'). Server stays server-only."""
        problem = load_problem(problem_path)
        if not problem.question.strip():
            log.warning("problem.toml has an empty question; ignoring")
            return False

        started, _rs = self.store.start_run(problem.question, if_not_running=True)
        if not started:
            log.warning("a run is already running; not re-arming from %s", problem_path)
            return False

        # No task is created here: the orchestrator decomposes the question into sub-tasks.
        console(f"run armed from {problem_path}: {problem.question!r} (orchestrator will decompose it)")
        log.info("run started from %s: %s", problem_path, problem.question)
        return True

    def _run_mcp(self) -> None:
        auth_note = " (api-key auth enabled)" if self.cfg.mcp.api_key else ""
        console(f"erebor-daemon: MCP server on http://{self.cfg.mcp.host}:{self.cfg.mcp.port}/mcp{auth_note}")
        log.info("MCP streamable HTTP on %s:%s%s", self.cfg.mcp.host, self.cfg.mcp.port, auth_note)

        def _serve() -> None:
            import asyncio

            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            loop.run_until_complete(
                self.server.run_streamable_http_async(
                    host=self.cfg.mcp.host, port=self.cfg.mcp.port, streamable_http_path="/mcp"
                )
            )

        threading.Thread(target=_serve, daemon=True).start()

    def _run_dashboard(self) -> None:
        import uvicorn

        app = build_app(
            self.store,
            self.vectors,
            self.budget,
            artefacts_path=self.cfg.artefacts_path,
            orchestrator_stale_seconds=float(self.cfg.orchestrator_stale_seconds or 60.0),
            llm=self.llm,
            paper_max_turns=self.cfg.paper.max_turns,
            paper=self.cfg.paper,
        )
        console(f"erebor-daemon: dashboard on http://{self.cfg.dashboard.host}:{self.cfg.dashboard.port}")
        log.info("dashboard on %s:%s", self.cfg.dashboard.host, self.cfg.dashboard.port)
        uvicorn.run(app, host=self.cfg.dashboard.host, port=self.cfg.dashboard.port, log_level="warning")

    def _sweep_over_requeued(self) -> int:
        """Startup recovery of the queue before any agent can claim work.

        - Give up on tasks whose requeue tally exceeds max_requeues.
        - Reclaim only expired `running` leases (leaving live workers undisturbed).
        - Requeue transient failed tasks (e.g. LLM-connectivity blips) and cascade-fail any
          queued task that is now permanently blocked by a truly gave-up parent, so a
          deadlocked graph can finish instead of freezing.
        """
        n = self.store.give_up_requeued_over_cap(int(self.cfg.max_requeues or 0))
        if n:
            console(f"erebor-daemon: gave up on {n} task(s) over the requeue cap ({self.cfg.max_requeues})")
            log.warning("startup sweep: %s queued task(s) over requeue cap marked failed", n)
        reset_running = self.store.reset_expired_running()
        if reset_running:
            console(f"erebor-daemon: reclaimed {len(reset_running)} expired running task(s) back to queued")
            log.info("startup sweep: reclaimed %s expired running task(s) back to queued", len(reset_running))
        rec = self.store.recover_blocked_tasks(int(self.cfg.max_requeues or 0))
        if rec["requeued"]:
            console(f"erebor-daemon: requeued {len(rec['requeued'])} transient failed task(s)")
            log.warning("startup sweep: requeued %s transiently-failed tasks", len(rec["requeued"]))
        if rec["cascaded"]:
            console(f"erebor-daemon: cascade-failed {len(rec['cascaded'])} task(s) blocked behind a dead parent")
            log.warning("startup sweep: cascade-failed %s blocked tasks", len(rec["cascaded"]))
        return n + len(reset_running) + len(rec["requeued"]) + len(rec["cascaded"])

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
    time.sleep(delay)