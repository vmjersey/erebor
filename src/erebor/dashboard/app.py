"""FastAPI dashboard for monitoring and user intervention, served inside the daemon process."""
from __future__ import annotations

from fastapi import FastAPI

from ..config import PaperConfig
from ..llm import Budget, LLMClient
from ..store.db import TaskStore
from ..store.vectors import VectorStore
from .context import DashboardContext
from .routers import (
    build_agents_router,
    build_analytics_router,
    build_dag_router,
    build_memory_router,
    build_queue_router,
    build_reports_router,
    build_tasks_router,
)


def build_app(
    store: TaskStore,
    vectors: VectorStore | None,
    budget: Budget,
    artefacts_path: str = "artefacts",
    orchestrator_stale_seconds: float = 60.0,
    llm: LLMClient | None = None,
    paper_max_turns: int = 30,
    paper: PaperConfig | None = None,
) -> FastAPI:
    """Construct the Erebor FastAPI dashboard and mount its modular domain routers."""
    app = FastAPI(title="Erebor Dashboard")
    ctx = DashboardContext(
        store=store,
        vectors=vectors,
        budget=budget,
        artefacts_path=artefacts_path,
        orchestrator_stale_seconds=orchestrator_stale_seconds,
        llm=llm,
        paper_max_turns=paper_max_turns,
        paper=paper,
    )
    app.state.dashboard_context = ctx

    app.include_router(build_queue_router(ctx))
    app.include_router(build_dag_router(ctx))
    app.include_router(build_agents_router(ctx))
    app.include_router(build_memory_router(ctx))
    app.include_router(build_analytics_router(ctx))
    app.include_router(build_reports_router(ctx))
    app.include_router(build_tasks_router(ctx))
    return app
