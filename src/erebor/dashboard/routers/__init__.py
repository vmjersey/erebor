"""FastAPI APIRouter modules for the Erebor dashboard."""
from __future__ import annotations

from .agents import build_agents_router
from .analytics import build_analytics_router
from .dag import build_dag_router
from .memory import build_memory_router
from .queue import build_queue_router
from .reports import build_reports_router
from .tasks import build_tasks_router

__all__ = [
    "build_agents_router",
    "build_analytics_router",
    "build_dag_router",
    "build_memory_router",
    "build_queue_router",
    "build_reports_router",
    "build_tasks_router",
]
