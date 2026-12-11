"""Shared runtime context and thread-safe paper job runner for dashboard routers."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
import threading
from typing import Any

from ..llm import Budget, LLMClient
from ..paper import generate_research_paper, write_paper_markdown
from ..store.db import RunState, TaskStore
from ..store.vectors import VectorStore


class PaperJobRunner:
    """Thread-safe controller for background research-paper generation."""

    def __init__(
        self,
        store: TaskStore,
        vectors: VectorStore | None,
        llm: LLMClient | None,
        artefacts_path: str,
        max_turns: int = 30,
    ) -> None:
        self._store = store
        self._vectors = vectors
        self._llm = llm
        self._artefacts_path = artefacts_path
        self._max_turns = max(1, int(max_turns or 30))
        self._lock = threading.Lock()
        self._state: dict[str, Any] = {
            "running": False,
            "stage": "idle",
            "message": "",
            "error": None,
            "activity": [],
        }

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "running": self._state["running"],
                "stage": self._state["stage"],
                "message": self._state["message"],
                "error": self._state["error"],
                "activity": list(self._state["activity"]),
            }

    def record_progress(self, stage: str, message: str, partial_md: str | None = None) -> None:
        ts = datetime.now(timezone.utc).isoformat()
        with self._lock:
            self._state["stage"] = stage
            self._state["message"] = message
            self._state["activity"].append({"ts": ts, "stage": stage, "message": message})
            if len(self._state["activity"]) > 100:
                self._state["activity"] = self._state["activity"][-100:]
        if partial_md and partial_md.strip():
            self._store.save_paper(partial_md, archive=False)

    def has_report_source(self, rs: RunState) -> bool:
        if rs.final_report and rs.final_report.strip():
            return True
        for p in (Path("report.md"), Path(self._artefacts_path) / "report.md"):
            if p.is_file():
                return True
        return bool(self._store.get_tasks(["verified"]))

    def resolve_report_text(self, rs: RunState) -> str:
        report_text = rs.final_report or ""
        if not report_text.strip():
            for p in (Path("report.md"), Path(self._artefacts_path) / "report.md"):
                if p.is_file():
                    try:
                        report_text = p.read_text(encoding="utf-8")
                        break
                    except OSError:
                        pass
        if not report_text.strip():
            tasks = self._store.get_tasks(["verified"])
            if tasks:
                report_text = self._store.format_report(tasks, question=rs.question)
        return report_text

    def has_live_llm(self) -> bool:
        if self._llm is None:
            return False
        if hasattr(self._llm, "has_live_api_key"):
            return bool(self._llm.has_live_api_key())
        return bool((getattr(getattr(self._llm, "config", None), "api_key", "") or "").strip())

    @property
    def default_max_turns(self) -> int:
        return self._max_turns

    def start(self, rs: RunState, report_text: str, *, max_turns: int | None = None) -> bool:
        """Start generation if not already running; returns True if launched."""
        if not self.has_live_llm():
            raise RuntimeError(
                "No configured LLM API key on the daemon. Configure [llm] api_key in erebor.toml and restart the daemon."
            )
        eff_turns = (
            max(1, min(200, int(max_turns)))
            if (max_turns is not None and int(max_turns) > 0)
            else self._max_turns
        )
        with self._lock:
            if self._state["running"]:
                return False
            self._state["running"] = True
            self._state["error"] = None
            self._state["activity"] = []

        self.record_progress("start", f"Starting agentic paper generation loop (max_turns={eff_turns})...")

        def _worker() -> None:
            try:
                paper_text = generate_research_paper(
                    report_text,
                    question=rs.question,
                    llm=self._llm,
                    store=self._store,
                    vectors=self._vectors,
                    artefacts_path=self._artefacts_path,
                    max_turns=eff_turns,
                    on_progress=self.record_progress,
                    require_llm=True,
                )
                self._store.save_paper(paper_text)
                saved_path = write_paper_markdown(self._artefacts_path, paper_text)
                suffix = f" -> {saved_path}" if saved_path else ""
                self.record_progress("done", f"Research paper ready ({len(paper_text)} chars{suffix})")
            except Exception as exc:  # noqa: BLE001
                with self._lock:
                    self._state["error"] = f"{type(exc).__name__}: {exc}"
                self.record_progress("error", f"Failed: {type(exc).__name__}: {exc}")
            finally:
                with self._lock:
                    self._state["running"] = False

        threading.Thread(target=_worker, daemon=True).start()
        return True


@dataclass
class DashboardContext:
    """Shared dependencies passed into every dashboard APIRouter."""

    store: TaskStore
    vectors: VectorStore | None
    budget: Budget
    artefacts_path: str = "artefacts"
    orchestrator_stale_seconds: float = 60.0
    llm: LLMClient | None = None
    paper_max_turns: int = 30
    paper_runner: PaperJobRunner = field(init=False)

    def __post_init__(self) -> None:
        self.paper_runner = PaperJobRunner(
            store=self.store,
            vectors=self.vectors,
            llm=self.llm,
            artefacts_path=self.artefacts_path,
            max_turns=self.paper_max_turns,
        )

    def artefact_path(self, relpath: str) -> Path:
        return Path(self.artefacts_path) / relpath

    def requeue_task(self, task_id: int) -> None:
        task = self.store.get_task(task_id)
        if task and task.state in ("completed", "failed", "verified", "removed"):
            cid = self.store.forget_embedding(task_id)
            if cid and self.vectors is not None:
                self.vectors.delete(cid, task_id=task_id)
            self.store.delete_kg_for_task(task_id)
            self.store.set_result(task_id, "")
            self.store.transition(task_id, "queued", actor="dashboard", detail="requeued from dashboard")
