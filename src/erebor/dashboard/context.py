"""Shared runtime context and thread-safe paper job runner for dashboard routers."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
import threading
from typing import Any

from ..config import PaperConfig
from ..llm import Budget, LLMClient, TaggedBudget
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
        paper: PaperConfig | None = None,
        budget: Budget | None = None,
    ) -> None:
        self._store = store
        self._vectors = vectors
        self._llm = llm
        self._budget = budget
        self._artefacts_path = artefacts_path
        self._paper_cfg = paper or PaperConfig(max_turns=max(1, int(max_turns or 30)))
        self._max_turns = max(1, int(self._paper_cfg.max_turns or max_turns or 30))
        self._lock = threading.Lock()
        self._state: dict[str, Any] = {
            "running": False,
            "stage": "idle",
            "message": "",
            "error": None,
            "activity": self._load_persisted_activity(),
        }

    def _activity_log_path(self) -> Path | None:
        if not self._artefacts_path:
            return None
        return Path(self._artefacts_path) / "paper_metadata" / "live_activity.json"

    def _load_persisted_activity(self) -> list[dict[str, str]]:
        """Reload the last paper run's activity log across daemon restarts (best-effort)."""
        import json

        p = self._activity_log_path()
        if p and p.is_file():
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(data, list):
                    return [r for r in data[-100:] if isinstance(r, dict)]
            except Exception:  # noqa: BLE001
                pass
        # Fallback: reconstruct compact activity from paper_metadata/turn_trace.jsonl if present
        if self._artefacts_path:
            tt = Path(self._artefacts_path) / "paper_metadata" / "turn_trace.jsonl"
            if tt.is_file():
                out: list[dict[str, str]] = []
                try:
                    for line in tt.read_text(encoding="utf-8").splitlines()[-100:]:
                        if not line.strip():
                            continue
                        d = json.loads(line)
                        tcs = ", ".join(t.get("name", "") for t in (d.get("tool_calls") or [])) or "(no tools)"
                        out.append(
                            {
                                "ts": str(d.get("ts") or ""),
                                "stage": str(d.get("phase") or "turn"),
                                "message": f"Turn {d.get('turn')}/{d.get('max_turns')} ({d.get('elapsed_s', 0)}s): {tcs}",
                            }
                        )
                    return out
                except Exception:  # noqa: BLE001
                    pass
        return []

    def _persist_activity(self, items: list[dict[str, str]]) -> None:
        import json

        p = self._activity_log_path()
        if not p:
            return
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(items[-100:], indent=2), encoding="utf-8")
        except OSError:
            pass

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
            snapshot_items = list(self._state["activity"])
        self._persist_activity(snapshot_items)
        if partial_md and partial_md.strip():
            self._store.save_paper(partial_md, archive=False)

    def has_report_source(self, rs: RunState) -> bool:
        if self._store.get_tasks(["verified"]):
            return True
        return bool(rs.final_report and rs.final_report.strip())

    def resolve_report_text(self, rs: RunState) -> str:
        """Compile the working report on the fly from all verified tasks (no report.md required)."""
        tasks = self._store.get_tasks(["verified"])
        if tasks:
            return self._store.format_report(tasks, question=rs.question)
        return (rs.final_report or "").strip()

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
            max(1, min(1000, int(max_turns)))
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
                paper_stats: dict[str, Any] = {}
                paper_llm: Any = self._llm
                if paper_llm is not None and hasattr(paper_llm, "with_budget") and self._budget is not None:
                    tagged = TaggedBudget(
                        self._budget,
                        lambda inp, out, cost, model: self._store.record_daemon_usage("paper", model, inp, out, cost),
                    )
                    paper_llm = paper_llm.with_budget(tagged)
                paper_text = generate_research_paper(
                    report_text,
                    question=rs.question,
                    llm=paper_llm,
                    store=self._store,
                    vectors=self._vectors,
                    artefacts_path=self._artefacts_path,
                    max_turns=eff_turns,
                    kg_hops=self._paper_cfg.kg_hops,
                    thread_num=self._paper_cfg.thread_num,
                    temperature=self._paper_cfg.temperature,
                    outline_passes=self._paper_cfg.outline_passes,
                    max_output_tokens=self._paper_cfg.max_output_tokens,
                    on_progress=self.record_progress,
                    require_llm=True,
                    stats_out=paper_stats,
                )
                self._store.save_paper(
                    paper_text,
                    turns_used=int(paper_stats.get("turns_used") or 0),
                    max_turns=int(paper_stats.get("max_turns") or eff_turns),
                )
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
    paper: PaperConfig | None = None
    paper_runner: PaperJobRunner = field(init=False)

    def __post_init__(self) -> None:
        self.paper_runner = PaperJobRunner(
            store=self.store,
            vectors=self.vectors,
            llm=self.llm,
            artefacts_path=self.artefacts_path,
            max_turns=self.paper_max_turns,
            paper=self.paper,
            budget=self.budget,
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
