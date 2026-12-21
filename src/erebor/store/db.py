"""SQLite-backed store: tasks, agents, run/counter state, and the task state machine."""
from __future__ import annotations

import json
import os
import re
import sqlite3
import threading
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Iterable

from ..config import DEFAULT_DIFFICULTY, RESUME_CONTEXT_CHARS, EREBOR_STATES, normalize_difficulty
from ..logging import AuditLog
from .kg_store import KnowledgeGraphStore, _placeholders
from .schema import apply_schema_and_migrations

VALID_TRANSITIONS = {
    "proposed": {"queued", "removed"},
    "queued": {"running", "removed"},
    "running": {"completed", "failed", "removed"},
    "completed": {"verified", "queued", "failed", "removed"},
    "failed": {"queued", "removed"},
    "verified": {"queued", "removed"},
    "removed": {"queued"},
}


# A task's depends_on parents are "terminal" when they reach any of these states; a task
# whose parents are all verified (or that has no parents) is ready to be claimed. `failed`
# is the terminal state for an original task that was superseded by replacement sub-tasks or
# that the orchestrator gave up on (requeued past max_requeues).
TERMINAL_STATES = ("verified", "removed", "failed")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _guess_mime(name: str, kind: str) -> str:
    if kind == "image":
        return "image/png"
    if name.endswith(".md"):
        return "text/markdown"
    if name.endswith(".py"):
        return "text/x-python"
    if name.endswith(".json"):
        return "application/json"
    if name.endswith(".csv"):
        return "text/csv"
    return "text/plain"


def _compute_dag_depths(
    parents_map: dict[int, list[int]],
    valid_ids: set[int] | None = None,
) -> dict[int, int]:
    """Compute longest path depth from any root (0 for roots) for every node in `parents_map`."""
    memo: dict[int, int] = {}

    def _depth(tid: int, stack: set[int]) -> int:
        if tid in memo:
            return memo[tid]
        if tid in stack:
            return 0
        raw_parents = parents_map.get(tid) or []
        parents = [p for p in raw_parents if p in valid_ids] if valid_ids is not None else raw_parents
        if not parents:
            memo[tid] = 0
            return 0
        stack.add(tid)
        depth = 1 + max(_depth(p, stack) for p in parents)
        stack.remove(tid)
        memo[tid] = depth
        return depth

    keys = valid_ids if valid_ids is not None else set(parents_map.keys())
    for tid in keys:
        _depth(tid, set())
    return memo


def _task_as_dict(t: Task) -> dict[str, Any]:
    return t.to_dict()


@dataclass
class Task:
    id: int
    title: str
    description: str
    result: str | None = None
    required_agent_type: str | None = None
    difficulty: str = DEFAULT_DIFFICULTY
    priority: int = 0
    state: str = "proposed"
    created_by: str = ""
    created_at: str = ""
    updated_at: str = ""
    lease_until: str | None = None
    lease_owner: str | None = None
    followup_of: int | None = None
    followup_depth: int = 0
    requeue_count: int = 0
    resume_context: str = ""
    children_generated: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "description": self.description,
            "result": self.result,
            "required_agent_type": self.required_agent_type,
            "difficulty": self.difficulty,
            "priority": self.priority,
            "state": self.state,
            "created_by": self.created_by,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "followup_of": self.followup_of,
            "followup_depth": self.followup_depth,
            "requeue_count": self.requeue_count,
            "resume_context": self.resume_context,
            "children_generated": self.children_generated,
        }


@dataclass
class Agent:
    id: int
    name: str
    agent_type: str
    status: str = "idle"   # derived: "working" while holding a live running task, else "idle"
    pid: int | None = None
    created_at: str = ""
    uid: str = ""          # persistent unique id, anchored to the agent's run directory
    workdir: str = ""      # directory the agent runs from (its identity key)
    hostname: str = ""
    current_type: str = ""  # agent-type of the task the agent is currently working
    last_seen: str = ""     # ISO timestamp of the agent's most recent heartbeat
    status_message: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "agent_type": self.agent_type,
            "status": self.status,
            "pid": self.pid,
            "uid": self.uid,
            "workdir": self.workdir,
            "hostname": self.hostname,
            "current_type": self.current_type or self.agent_type,
            "created_at": self.created_at,
            "last_seen": self.last_seen,
            "status_message": self.status_message,
        }


@dataclass
class RunState:
    question: str = ""
    status: str = "idle"  # idle | running | paused | answered | ended | budget_exhausted
    final_report: str | None = None
    final_paper: str | None = None
    started_at: str | None = None
    awaiting_steering: bool = False
    expand_request: int = 0
    steering_direction: str = ""
    auto_paused: bool = False
    pause_reason: str = ""


class TaskStore:
    """Thread-safe SQLite store with a WAL connection and enforced state transitions."""

    def __init__(self, path: str | Path, audit: AuditLog | None = None, actor: str = "system") -> None:
        path = str(path)
        Path(path).parent.mkdir(parents=True, exist_ok=True) if str(Path(path).parent) else None
        self._lock = threading.RLock()
        self.audit = audit or AuditLog("audit.jsonl")
        self.actor = actor
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._create_schema()
        self._kg = KnowledgeGraphStore(self._conn, self._lock)

    def _create_schema(self) -> None:
        with self._lock:
            apply_schema_and_migrations(self._conn)

    def get_completed_unverified(self, older_than_seconds: float = 60.0) -> list[Task]:
        """Tasks still in `completed` that were last updated more than `older_than_seconds` ago
        (i.e. likely awaiting/blocked on the orchestrator's verification)."""
        now = datetime.now(timezone.utc)
        with self._lock:
            rows = self._conn.execute("SELECT * FROM tasks WHERE state='completed'").fetchall()
        out: list[Task] = []
        for r in rows:
            task = self._row_to_task(r)
            try:
                updated = datetime.fromisoformat(task.updated_at)
                if (now - updated).total_seconds() > older_than_seconds:
                    out.append(task)
            except (TypeError, ValueError):
                out.append(task)  # unparseable timestamps are treated as stale
        return out

    # ---- generic counters / run state ----
    def set_run(self, state: RunState) -> None:
        with self._lock, self._conn:
            data = {
                "question": state.question,
                "status": state.status,
                "final_report": state.final_report or "",
                "final_paper": state.final_paper or "",
                "started_at": state.started_at or "",
                "awaiting_steering": "1" if state.awaiting_steering else "0",
                "expand_request": str(max(0, int(state.expand_request or 0))),
                "steering_direction": state.steering_direction or "",
                "auto_paused": "1" if state.auto_paused else "0",
                "pause_reason": state.pause_reason or "",
            }
            for k, v in data.items():
                self._conn.execute(
                    "INSERT INTO run_state(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                    (k, v),
                )
            self._conn.commit()

    def get_run(self) -> RunState:
        with self._lock:
            rows = {r["key"]: r["value"] for r in self._conn.execute("SELECT key,value FROM run_state")}
        try:
            exp_req = max(0, int(rows.get("expand_request") or 0))
        except (TypeError, ValueError):
            exp_req = 0
        return RunState(
            question=rows.get("question", ""),
            status=rows.get("status", "idle"),
            final_report=rows.get("final_report") or None,
            final_paper=rows.get("final_paper") or None,
            started_at=rows.get("started_at") or None,
            awaiting_steering=rows.get("awaiting_steering") == "1",
            expand_request=exp_req,
            steering_direction=rows.get("steering_direction", "") or "",
            auto_paused=rows.get("auto_paused") == "1",
            pause_reason=rows.get("pause_reason", "") or "",
        )

    def set_steering_direction(self, direction: str) -> RunState:
        """Persist human steering direction injected into future orchestrator prompts."""
        clean = (direction or "").strip()
        with self._lock:
            rs = self.get_run()
            rs.steering_direction = clean
            self.set_run(rs)
            return rs

    def add_orchestrator_message(
        self,
        prompt: str,
        kind: str = "question",
        requested_count: int = 0,
    ) -> dict[str, Any]:
        """Enqueue a human question or direction-spawn request for the orchestrator."""
        clean = (prompt or "").strip()
        if not clean:
            raise ValueError("prompt cannot be empty")
        k = "direction" if (kind or "").strip().lower() == "direction" else "question"
        req_n = max(0, min(100, int(requested_count or 0)))
        now = _now()
        with self._lock, self._conn:
            cur = self._conn.execute(
                "INSERT INTO orchestrator_messages(ts, kind, prompt, response, status, tasks_created, requested_count, answered_at) "
                "VALUES(?, ?, ?, '', 'pending', '[]', ?, NULL)",
                (now, k, clean, req_n),
            )
            mid = int(cur.lastrowid)
            row = self._conn.execute("SELECT * FROM orchestrator_messages WHERE id=?", (mid,)).fetchone()
        return self._row_to_orch_msg(row)

    def get_orchestrator_messages(self, status: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        lim = max(1, min(200, int(limit or 50)))
        with self._lock:
            if status:
                rows = self._conn.execute(
                    "SELECT * FROM orchestrator_messages WHERE status=? ORDER BY id ASC LIMIT ?",
                    (status, lim),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM orchestrator_messages ORDER BY id DESC LIMIT ?",
                    (lim,),
                ).fetchall()
                rows = list(reversed(rows))
        return [self._row_to_orch_msg(r) for r in rows]

    def answer_orchestrator_message(
        self,
        message_id: int,
        response: str,
        *,
        status: str = "answered",
        tasks_created: list[int] | None = None,
    ) -> dict[str, Any] | None:
        st = status if status in ("answered", "error", "pending") else "answered"
        tids = [int(t) for t in (tasks_created or [])]
        now = _now()
        with self._lock, self._conn:
            cur = self._conn.execute(
                "UPDATE orchestrator_messages SET response=?, status=?, tasks_created=?, answered_at=? WHERE id=?",
                (str(response or ""), st, json.dumps(tids), now, int(message_id)),
            )
            if cur.rowcount == 0:
                return None
            row = self._conn.execute("SELECT * FROM orchestrator_messages WHERE id=?", (int(message_id),)).fetchone()
        return self._row_to_orch_msg(row)

    def clear_orchestrator_messages(self) -> int:
        with self._lock, self._conn:
            cur = self._conn.execute("DELETE FROM orchestrator_messages")
            return int(cur.rowcount or 0)

    @staticmethod
    def _row_to_orch_msg(r: sqlite3.Row) -> dict[str, Any]:
        try:
            tids = json.loads(r["tasks_created"] or "[]")
            if not isinstance(tids, list):
                tids = []
        except (TypeError, ValueError):
            tids = []
        req_n = int(r["requested_count"] or 0) if "requested_count" in r.keys() else 0
        return {
            "id": int(r["id"]),
            "ts": r["ts"],
            "kind": r["kind"],
            "prompt": r["prompt"],
            "response": r["response"] or "",
            "status": r["status"],
            "tasks_created": [int(x) for x in tids if str(x).isdigit()],
            "requested_count": req_n,
            "answered_at": r["answered_at"],
        }

    def request_expansion(self, count: int) -> RunState:
        """Queue a human-steered request for the orchestrator to generate `count` additional tasks."""
        n = max(1, min(100, int(count or 1)))
        with self._lock:
            rs = self.get_run()
            rs.expand_request = int(rs.expand_request or 0) + n
            rs.awaiting_steering = False
            if rs.status == "answered":
                rs.status = "running"
            self.set_run(rs)
            return rs

    def set_steering(self, awaiting: bool, consume_expand: int = 0) -> RunState:
        """Update human-steering flag and optionally consume part/all of `expand_request`."""
        with self._lock:
            rs = self.get_run()
            rs.awaiting_steering = bool(awaiting)
            if consume_expand:
                rs.expand_request = max(0, int(rs.expand_request or 0) - int(consume_expand))
            self.set_run(rs)
            return rs

    @staticmethod
    def _extract_paper_title(markdown: str) -> str:
        for line in (markdown or "").splitlines():
            s = line.strip()
            if s.startswith("# "):
                return s[2:].strip()[:200]
        return "Research Paper"

    def save_paper(
        self,
        paper: str,
        *,
        archive: bool = True,
        turns_used: int = 0,
        max_turns: int = 0,
    ) -> RunState:
        """Persist a generated research paper in run_state and (when `archive=True`) append to paper_versions."""
        clean = (paper or "").strip()
        eff_turns_used = max(0, int(turns_used or 0))
        eff_max_turns = max(0, int(max_turns or 0))
        with self._lock:
            rs = self.get_run()
            prev = (rs.final_paper or "").strip()
            rs.final_paper = clean or None
            self.set_run(rs)
            if clean:
                with self._conn:
                    row = self._conn.execute("SELECT MAX(version) AS mv FROM paper_versions").fetchone()
                    max_v = int(row["mv"] or 0) if row else 0
                    verified_cnt = int(
                        self._conn.execute("SELECT COUNT(*) FROM tasks WHERE state='verified'").fetchone()[0]
                    )
                    # Backfill legacy final_paper as v1 so pre-existing papers aren't lost on regeneration.
                    if max_v == 0 and prev and prev != clean:
                        self._conn.execute(
                            "INSERT INTO paper_versions(version, title, content, verified_tasks, turns_used, max_turns, created_at) "
                            "VALUES(?, ?, ?, ?, 0, 0, ?)",
                            (1, self._extract_paper_title(prev), prev, verified_cnt, rs.started_at or _now()),
                        )
                        max_v = 1
                    if archive:
                        next_v = max_v + 1
                        self._conn.execute(
                            "INSERT INTO paper_versions(version, title, content, verified_tasks, turns_used, max_turns, created_at) "
                            "VALUES(?, ?, ?, ?, ?, ?, ?)",
                            (
                                next_v,
                                self._extract_paper_title(clean),
                                clean,
                                verified_cnt,
                                eff_turns_used,
                                eff_max_turns,
                                _now(),
                            ),
                        )
            return rs

    def list_paper_versions(self) -> list[dict[str, Any]]:
        """List all saved paper versions newest-first (metadata only, without full content)."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, version, title, LENGTH(content) AS length, verified_tasks, turns_used, max_turns, created_at "
                "FROM paper_versions ORDER BY version DESC, id DESC"
            ).fetchall()
            if rows:
                return [
                    {
                        "id": int(r["id"]),
                        "version": int(r["version"]),
                        "title": r["title"] or "Research Paper",
                        "length": int(r["length"] or 0),
                        "verified_tasks": int(r["verified_tasks"] or 0),
                        "turns_used": int(r["turns_used"] or 0),
                        "max_turns": int(r["max_turns"] or 0),
                        "created_at": r["created_at"] or "",
                    }
                    for r in rows
                ]
            rs = self.get_run()
            if rs.final_paper:
                return [
                    {
                        "id": 0,
                        "version": 1,
                        "title": self._extract_paper_title(rs.final_paper),
                        "length": len(rs.final_paper),
                        "verified_tasks": int(
                            self._conn.execute("SELECT COUNT(*) FROM tasks WHERE state='verified'").fetchone()[0]
                        ),
                        "turns_used": 0,
                        "max_turns": 0,
                        "created_at": rs.started_at or "",
                    }
                ]
        return []

    def get_paper_version(self, version: int) -> dict[str, Any] | None:
        """Fetch a specific paper version (including full markdown content) by version number."""
        v = int(version)
        with self._lock:
            r = self._conn.execute(
                "SELECT id, version, title, content, verified_tasks, turns_used, max_turns, created_at "
                "FROM paper_versions WHERE version=? ORDER BY id DESC LIMIT 1",
                (v,),
            ).fetchone()
            if r:
                return {
                    "id": int(r["id"]),
                    "version": int(r["version"]),
                    "title": r["title"] or "Research Paper",
                    "content": r["content"] or "",
                    "length": len(r["content"] or ""),
                    "verified_tasks": int(r["verified_tasks"] or 0),
                    "turns_used": int(r["turns_used"] or 0),
                    "max_turns": int(r["max_turns"] or 0),
                    "created_at": r["created_at"] or "",
                }
            if v == 1:
                rs = self.get_run()
                if rs.final_paper:
                    return {
                        "id": 0,
                        "version": 1,
                        "title": self._extract_paper_title(rs.final_paper),
                        "content": rs.final_paper,
                        "length": len(rs.final_paper),
                        "verified_tasks": int(
                            self._conn.execute("SELECT COUNT(*) FROM tasks WHERE state='verified'").fetchone()[0]
                        ),
                        "created_at": rs.started_at or "",
                    }
        return None

    def set_agent_types(self, agent_types: list[dict[str, Any]]) -> None:
        """Persist orchestrator-defined [[agent_types]] JSON in run_state for workers to inherit."""
        import json

        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO run_state(key,value) VALUES('agent_types',?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (json.dumps(agent_types),),
            )
            self._conn.commit()

    def get_agent_types(self) -> list[dict[str, Any]]:
        """Return persisted [[agent_types]] definitions (empty list if none registered yet)."""
        import json

        with self._lock:
            row = self._conn.execute("SELECT value FROM run_state WHERE key='agent_types'").fetchone()
        if not row or not row["value"]:
            return []
        try:
            data = json.loads(row["value"])
            return data if isinstance(data, list) else []
        except Exception:  # noqa: BLE001
            return []

    def set_tool_configs(self, tools: dict[str, dict[str, Any]]) -> None:
        """Persist orchestrator-defined [tools.*] JSON in run_state for workers to inherit."""
        import json

        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO run_state(key,value) VALUES('tool_configs',?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (json.dumps(tools or {}),),
            )
            self._conn.commit()

    def get_tool_configs(self) -> dict[str, dict[str, Any]]:
        """Return persisted [tools.*] definitions published by the orchestrator (or {})."""
        import json

        with self._lock:
            row = self._conn.execute("SELECT value FROM run_state WHERE key='tool_configs'").fetchone()
        if not row or not row["value"]:
            return {}
        try:
            data = json.loads(row["value"])
            return data if isinstance(data, dict) else {}
        except Exception:  # noqa: BLE001
            return {}

    def set_agent_llm_configs(self, configs: dict[str, dict[str, Any]]) -> None:
        """Persist orchestrator-defined [llm.easy|medium|hard] worker configs in run_state."""
        import json

        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO run_state(key,value) VALUES('agent_llm_configs',?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (json.dumps(configs or {}),),
            )
            self._conn.commit()

    def get_agent_llm_configs(self) -> dict[str, dict[str, Any]]:
        """Return persisted [llm.easy|medium|hard] worker configs published by the orchestrator (or {})."""
        import json

        with self._lock:
            row = self._conn.execute("SELECT value FROM run_state WHERE key='agent_llm_configs'").fetchone()
        if not row or not row["value"]:
            return {}
        try:
            data = json.loads(row["value"])
            return data if isinstance(data, dict) else {}
        except Exception:  # noqa: BLE001
            return {}

    def start_run(self, question: str, if_not_running: bool = False) -> tuple[bool, RunState]:
        """Arm or start a run with `question`. Returns (started, run_state)."""
        with self._lock:
            rs = self.get_run()
            if if_not_running and rs.status == "running":
                return False, rs
            rs.question = question
            rs.status = "running"
            rs.started_at = rs.started_at or _now()
            self.set_run(rs)
            return True, rs

    def pause_run(self, *, auto: bool = False, reason: str = "") -> tuple[bool, RunState]:
        """Soft-pause a running run (blocks new claims & orchestrator ticks; running tasks finish naturally)."""
        with self._lock:
            rs = self.get_run()
            if rs.status != "running":
                return False, rs
            rs.status = "paused"
            rs.auto_paused = bool(auto)
            rs.pause_reason = (reason or "").strip()[:300]
            self.set_run(rs)
            return True, rs

    def resume_or_start_run(self, *, auto_only: bool = False) -> tuple[bool, RunState]:
        """Resume a `paused` run or start an `idle` run that already has a question.

        When `auto_only=True`, only resumes a run that was auto-paused (never overrides a manual pause).
        """
        with self._lock:
            rs = self.get_run()
            if rs.status == "paused":
                if auto_only and not rs.auto_paused:
                    return False, rs
                rs.status = "running"
                rs.auto_paused = False
                rs.pause_reason = ""
                rs.started_at = rs.started_at or _now()
                self.set_run(rs)
                return True, rs
            if not auto_only and rs.status == "idle" and (rs.question or "").strip():
                rs.status = "running"
                rs.auto_paused = False
                rs.pause_reason = ""
                rs.started_at = rs.started_at or _now()
                self.set_run(rs)
                return True, rs
            return False, rs

    @staticmethod
    def format_report(tasks: Iterable[Task | dict[str, Any]], intro: str | None = None, question: str = "") -> str:
        """Format a markdown research report from verified tasks."""
        lines = ["# Research Report", ""]
        if intro is not None:
            lines.append(intro)
        elif question:
            lines.append(f"Question: {question}")

        def _prio(item: Task | dict[str, Any]) -> int:
            return int(item["priority"] if isinstance(item, dict) else item.priority)

        def _field(item: Task | dict[str, Any], name: str) -> str:
            val = item.get(name) if isinstance(item, dict) else getattr(item, name, None)
            return val or ""

        for t in sorted(tasks, key=_prio, reverse=True):
            lines.append(f"\n## {_field(t, 'title')}\n\n{_field(t, 'description')}\n\n{_field(t, 'result')}")
        return "\n".join(lines)

    def finalize_report(self, intro: str | None = None) -> tuple[RunState, int]:
        """Build the final report from all verified tasks and mark the run answered."""
        with self._lock:
            rs = self.get_run()
            tasks = self.get_tasks(["verified"])
            report = self.format_report(tasks, intro=intro, question=rs.question)
            rs.final_report = report.strip() or None
            rs.status = "answered"
            self.set_run(rs)
            return rs, len(tasks)

    def bump_counter(self, key: str, delta: float) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO counters(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=counters.value+excluded.value",
                (key, delta),
            )
            self._conn.commit()

    def get_counter(self, key: str) -> float:
        with self._lock:
            row = self._conn.execute("SELECT value FROM counters WHERE key=?", (key,)).fetchone()
            return float(row["value"]) if row else 0.0

    def get_counters(self) -> dict[str, float]:
        with self._lock:
            return {r["key"]: float(r["value"]) for r in self._conn.execute("SELECT key,value FROM counters")}

    def record_global_usage(self, inp: int, out: int, cost: float, model: str) -> None:
        """Persist global and per-model token/cost deltas in `counters`."""
        self.bump_counter("tokens_in", inp)
        self.bump_counter("tokens_out", out)
        self.bump_counter("cost", cost)
        self.bump_counter(f"tokens_in.{model}", inp)
        self.bump_counter(f"tokens_out.{model}", out)
        self.bump_counter(f"cost.{model}", cost)

    def get_model_usage(self) -> dict[str, dict[str, Any]]:
        """Reconstruct per-model usage breakdown from persisted `counters`."""
        per: dict[str, dict[str, Any]] = {}
        for key, val in self.get_counters().items():
            if key.startswith(("tokens_in.", "tokens_out.", "cost.")):
                prefix, model = key.split(".", 1)
                entry = per.setdefault(model, {"tokens_in": 0, "tokens_out": 0, "cost": 0.0})
                if prefix == "cost":
                    entry["cost"] = float(val) or 0.0
                else:
                    entry[prefix] = int(val)
        return per

    def record_task_usage(self, task_id: int, model: str, tokens_in: int, tokens_out: int, cost: float) -> None:
        """Accumulate per-task token/cost usage, keyed by (task, model)."""
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO task_usage(task_id, model, tokens_in, tokens_out, cost) VALUES(?,?,?,?,?) "
                "ON CONFLICT(task_id, model) DO UPDATE SET "
                "tokens_in=tokens_in+excluded.tokens_in, "
                "tokens_out=tokens_out+excluded.tokens_out, "
                "cost=cost+excluded.cost",
                (task_id, model, int(tokens_in), int(tokens_out), float(cost)),
            )
            self._conn.commit()

    def record_daemon_usage(self, category: str, model: str, tokens_in: int, tokens_out: int, cost: float) -> None:
        """Accumulate daemon-internal token/cost usage, keyed by (category, model)."""
        cat = (category or "other").strip().lower() or "other"
        mdl = str(model or "").strip()
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO daemon_usage(category, model, tokens_in, tokens_out, cost, calls) VALUES(?,?,?,?,?,1) "
                "ON CONFLICT(category, model) DO UPDATE SET "
                "tokens_in=tokens_in+excluded.tokens_in, "
                "tokens_out=tokens_out+excluded.tokens_out, "
                "cost=cost+excluded.cost, "
                "calls=calls+1",
                (cat, mdl, int(tokens_in), int(tokens_out), float(cost)),
            )
            self._conn.commit()

    def get_daemon_usage(self) -> list[dict[str, Any]]:
        """Per-(category, model) daemon usage rows, highest cost first."""
        with self._lock:
            return [
                {
                    "category": r["category"],
                    "model": r["model"],
                    "tokens_in": int(r["tokens_in"] or 0),
                    "tokens_out": int(r["tokens_out"] or 0),
                    "cost": float(r["cost"] or 0.0),
                    "calls": int(r["calls"] or 0),
                }
                for r in self._conn.execute(
                    "SELECT category, model, tokens_in, tokens_out, cost, calls "
                    "FROM daemon_usage ORDER BY cost DESC, (tokens_in + tokens_out) DESC, category ASC, model ASC"
                )
            ]

    def get_daemon_usage_by_category(self) -> list[dict[str, Any]]:
        """Aggregated daemon usage grouped by category, highest cost first."""
        with self._lock:
            return [
                {
                    "category": r["category"],
                    "tokens_in": int(r["tokens_in"] or 0),
                    "tokens_out": int(r["tokens_out"] or 0),
                    "cost": float(r["cost"] or 0.0),
                    "calls": int(r["calls"] or 0),
                }
                for r in self._conn.execute(
                    "SELECT category, SUM(tokens_in) AS tokens_in, SUM(tokens_out) AS tokens_out, "
                    "SUM(cost) AS cost, SUM(calls) AS calls "
                    "FROM daemon_usage GROUP BY category "
                    "ORDER BY cost DESC, (SUM(tokens_in) + SUM(tokens_out)) DESC, category ASC"
                )
            ]

    def get_task_usage(self, task_id: int) -> list[dict]:
        """Per-model usage rows for a single task."""
        with self._lock:
            return [
                {
                    "model": r["model"],
                    "tokens_in": r["tokens_in"],
                    "tokens_out": r["tokens_out"],
                    "cost": r["cost"],
                }
                for r in self._conn.execute(
                    "SELECT model, tokens_in, tokens_out, cost FROM task_usage WHERE task_id=? ORDER BY cost DESC",
                    (task_id,),
                )
            ]

    def get_usage_by_task(self) -> list[dict]:
        """Aggregated per-task usage (totals across models), worst-cost first."""
        with self._lock:
            return [
                {
                    "task_id": r["task_id"],
                    "model": r["model"],
                    "tokens_in": r["tokens_in"],
                    "tokens_out": r["tokens_out"],
                    "cost": r["cost"],
                }
                for r in self._conn.execute(
                    "SELECT task_id, model, SUM(tokens_in) AS tokens_in, SUM(tokens_out) AS tokens_out, SUM(cost) AS cost "
                    "FROM task_usage GROUP BY task_id ORDER BY cost DESC"
                )
            ]

    def get_model_task_stats(self) -> list[dict[str, Any]]:
        """Per-model task-solving stats (verified/solved, failed, first-pass, total, attributed cost).

        Attributes each task to the model from its latest `claim` activity (`model=...`),
        falling back to the highest-token model in `task_usage` for that task.
        """
        import re

        with self._lock:
            tasks = self._conn.execute(
                "SELECT id, state, requeue_count FROM tasks WHERE state != 'removed'"
            ).fetchall()
            claim_rows = self._conn.execute(
                "SELECT task_id, message FROM task_activity WHERE stage='claim' ORDER BY id ASC"
            ).fetchall()
            usage_rows = self._conn.execute(
                "SELECT task_id, model, tokens_in, tokens_out, cost FROM task_usage"
            ).fetchall()
            skill_rows = self._conn.execute(
                "SELECT task_id, detail, message FROM task_activity WHERE stage='skill'"
            ).fetchall()

        skills_by_task: dict[int, set[str]] = {}
        for r in skill_rows:
            name = str(r["detail"] or "").strip()
            if not name:
                m = re.search(r"loaded skill '([^']+)'", str(r["message"] or ""))
                if m:
                    name = m.group(1).strip()
            if name:
                skills_by_task.setdefault(int(r["task_id"]), set()).add(name)

        claim_model: dict[int, str] = {}
        for r in claim_rows:
            m = re.search(r"model=([^\s\)]+)", str(r["message"] or ""))
            if m:
                claim_model[int(r["task_id"])] = m.group(1).strip()

        usage_best: dict[int, tuple[int, str]] = {}
        cost_by_model: dict[str, float] = {}
        for r in usage_rows:
            tid = int(r["task_id"])
            mdl = str(r["model"] or "").strip()
            if not mdl:
                continue
            toks = int(r["tokens_in"] or 0) + int(r["tokens_out"] or 0)
            cost_by_model[mdl] = cost_by_model.get(mdl, 0.0) + float(r["cost"] or 0.0)
            prev = usage_best.get(tid)
            if prev is None or toks >= prev[0]:
                usage_best[tid] = (toks, mdl)

        stats: dict[str, dict[str, Any]] = {}
        for t in tasks:
            tid = int(t["id"])
            mdl = claim_model.get(tid) or (usage_best[tid][1] if tid in usage_best else "")
            if not mdl:
                continue
            entry = stats.setdefault(
                mdl,
                {
                    "model": mdl,
                    "verified": 0,
                    "first_pass": 0,
                    "failed": 0,
                    "total": 0,
                    "cost": 0.0,
                    "skill_tasks": 0,
                    "multi_skill_tasks": 0,
                },
            )
            entry["total"] += 1
            n_skills = len(skills_by_task.get(tid, ()))
            if n_skills >= 1:
                entry["skill_tasks"] += 1
            if n_skills >= 2:
                entry["multi_skill_tasks"] += 1
            st = str(t["state"] or "")
            if st == "verified":
                entry["verified"] += 1
                if int(t["requeue_count"] or 0) == 0:
                    entry["first_pass"] += 1
            elif st == "failed":
                entry["failed"] += 1

        for mdl, entry in stats.items():
            entry["cost"] = cost_by_model.get(mdl, 0.0)

        return sorted(stats.values(), key=lambda x: (-x["verified"], -x["total"], x["model"]))

    # ---- tasks ----
    def add_task(
        self,
        title: str,
        description: str,
        required_agent_type: str | None = None,
        priority: int = 0,
        state: str = "proposed",
        created_by: str = "",
        followup_of: int | None = None,
        resume_context: str | None = None,
        difficulty: str = DEFAULT_DIFFICULTY,
    ) -> Task:
        if state not in EREBOR_STATES:
            raise ValueError(f"invalid state {state}")
        norm_diff = normalize_difficulty(difficulty)
        created = _now()
        followup_depth = 0
        if followup_of is not None:
            parent = self.get_task(followup_of)
            followup_depth = (parent.followup_depth if parent else 0) + 1
            if resume_context is None and parent:
                resume_context = (parent.result or "")[-RESUME_CONTEXT_CHARS:]
        resume_context = resume_context or ""
        with self._lock, self._conn:
            cur = self._conn.execute(
                "INSERT INTO tasks(title,description,required_agent_type,difficulty,priority,state,created_by,created_at,updated_at,"
                "followup_of,followup_depth,final_retry,resume_context) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,?,0,?)",
                (title, description, required_agent_type, norm_diff, priority, state, created_by, created, created,
                 followup_of, followup_depth, resume_context),
            )
            tid = cur.lastrowid or 0
            self._conn.commit()
        if state == "proposed":
            self.audit.record(created_by or self.actor, tid, None, state, detail=title)
        return self.get_task(tid) or Task(id=tid, title=title, description=description)

    def get_task(self, task_id: int) -> Task | None:
        with self._lock:
            r = self._conn.execute("SELECT * FROM tasks WHERE id=?", (task_id,)).fetchone()
        return self._row_to_task(r) if r else None

    def get_tasks(self, states: Iterable[str] | None = None, actor_ok: bool = True) -> list[Task]:
        q = "SELECT * FROM tasks"
        params: list = []
        state_list = list(states) if states is not None else []
        if state_list:
            marks = ",".join("?" * len(state_list))
            q += f" WHERE state IN ({marks})"
            params.extend(state_list)
        q += " ORDER BY priority DESC, id"
        with self._lock:
            rows = self._conn.execute(q, params).fetchall()
        return [self._row_to_task(r) for r in rows]

    def transition(self, task_id: int, to_state: str, actor: str | None = None, detail: str = "") -> Task | None:
        actor = actor or self.actor
        with self._lock:
            task = self.get_task(task_id)
            if not task:
                return None
            if to_state not in VALID_TRANSITIONS.get(task.state, set()):
                raise ValueError(f"invalid transition {task.state} -> {to_state}")
            self._conn.execute(
                "UPDATE tasks SET state=?, updated_at=?, lease_until=?, lease_owner=? WHERE id=?",
                (to_state, _now(), None if to_state != "running" else task.lease_until,
                 None if to_state != "running" else task.lease_owner, task_id),
            )
            self._conn.commit()
        self.audit.record(actor, task_id, task.state, to_state, detail=detail)
        return self.get_task(task_id)

    def submit_result(self, task_id: int, result: str, actor: str | None = None) -> Task | None:
        """Atomically persist `result` and transition a running task to `completed`."""
        actor = actor or self.actor
        with self._lock:
            task = self.get_task(task_id)
            if not task:
                return None
            if "completed" not in VALID_TRANSITIONS.get(task.state, set()):
                raise ValueError(f"invalid transition {task.state} -> completed")
            self._conn.execute(
                "UPDATE tasks SET result=?, state='completed', updated_at=?, lease_until=NULL, lease_owner=NULL WHERE id=?",
                (result, _now(), task_id),
            )
            self._conn.commit()
        self.audit.record(actor, task_id, task.state, "completed", detail="")
        return self.get_task(task_id)

    def incr_requeue_count(self, task_id: int) -> None:
        """Increment a task's requeue tally (every retry the orchestrator grants)."""
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE tasks SET requeue_count=requeue_count+1, updated_at=? WHERE id=?",
                (_now(), task_id),
            )
            self._conn.commit()

    def give_up_requeued_over_cap(self, max_requeues: int) -> int:
        """Mark tasks whose requeue tally exceeds the cap as failed (terminal).

        Called at daemon startup so over-requeued tasks are never claimed/processed again,
        whatever their current state (queued, running orphaned by a crash, completed awaiting
        verification, failed, proposed). Strictly greater-than: a task at exactly
        ``max_requeues`` is a legitimately pending final attempt and is left alone.
        ``max_requeues <= 0`` means unlimited (no-op). Terminal tasks are never touched.
        """
        if not max_requeues or max_requeues <= 0:
            return 0
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, requeue_count, state FROM tasks "
                "WHERE state NOT IN ('verified','removed','failed') AND requeue_count > ?",
                (int(max_requeues),),
            ).fetchall()
            hits = [(r["id"], r["requeue_count"], r["state"]) for r in rows]
        if not hits:
            return 0
        with self._lock, self._conn:
            for tid, n, _ in hits:
                self._conn.execute(
                    "UPDATE tasks SET state='failed', updated_at=? WHERE id=?",
                    (_now(), tid),
                )
                self._conn.execute(
                    "INSERT INTO task_verdicts(task_id, ts, decision, note) VALUES(?,?,?,?)",
                    (tid, _now(), "failed", f"requeued {n} times (max {int(max_requeues)}); gave up at startup"),
                )
            self._conn.commit()
        for tid, n, from_state in hits:
            self.audit.record("daemon", tid, from_state, "failed", detail=f"over requeue cap ({int(max_requeues)}) at startup")
        return len(hits)

    def recover_blocked_tasks(self, max_requeues: int) -> dict[str, list[int]]:
        """Unblock a deadlocked dependency graph from terminal `failed` parents.

        Two steps, each idempotent and safe to run at daemon startup:

        1. Requeue *transient* failures: any `failed` task that has no follow-up carrying its
           work and whose requeue tally is under ``max_requeues`` is returned to `queued`
           (it failed e.g. on an LLM connectivity blip and should be retried). Tasks that were
           superseded by a follow-up/rewrite (``get_followups`` non-empty) or gave up after
           the requeue cap stay `failed` — those are genuine dead ends.

        2. Cascade-fail blocked descendants to a fixed point: every `queued` task whose parents
           can never all be verified (`unsatisfiable`) is marked `failed` recursively, so the
           work is definitively done and the run can reach a clean terminal state instead of
           freezing on permanently-blocked tasks.
        """
        requeued: list[int] = []
        cascaded: list[int] = []
        cap = int(max_requeues or 0)
        now = _now()

        candidates = [t for t in self.get_tasks(["failed"]) if not self.get_followups(t.id)]
        with self._lock, self._conn:
            for t in candidates:
                if cap and t.requeue_count >= cap:
                    continue  # genuinely gave up; keep failed
                self._conn.execute(
                    "UPDATE tasks SET state='queued', lease_until=NULL, lease_owner=NULL, updated_at=? WHERE id=?",
                    (now, t.id),
                )
                requeued.append(t.id)
            self._conn.commit()
        for tid in requeued:
            self.audit.record("daemon", tid, "failed", "queued", detail="recovered transient failure to queue at startup")

        changed = True
        while changed:
            changed = False
            for t in self.get_tasks(["queued"]):
                if self.unsatisfiable(t.id):
                    with self._lock, self._conn:
                        self._conn.execute(
                            "UPDATE tasks SET state='failed', updated_at=? WHERE id=?",
                            (_now(), t.id),
                        )
                        self._conn.commit()
                    self.audit.record("daemon", t.id, "queued", "failed", detail="blocked by unsatisfiable parent; cascade-recovered at startup")
                    cascaded.append(t.id)
                    changed = True
        return {"requeued": requeued, "cascaded": cascaded}

    # ---- leases (crash recovery / handoff) ----
    @staticmethod
    def _lease_expiry(ttl_seconds: float) -> str:
        return (datetime.now(timezone.utc) + timedelta(seconds=ttl_seconds)).isoformat()

    @staticmethod
    def lease_expired(lease_until: str | None) -> bool:
        if not lease_until:
            return False
        try:
            return datetime.now(timezone.utc) > datetime.fromisoformat(lease_until)
        except (TypeError, ValueError):
            return False

    def get_dependencies(self, task_id: int) -> list[int]:
        """Return the ids of tasks this task depends on (its parents)."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT depends_on FROM task_dependencies WHERE task_id=?", (task_id,)
            ).fetchall()
        return [r["depends_on"] for r in rows]

    def get_dependents(self, task_id: int) -> list[int]:
        """Return the ids of tasks that depend on this task (its children)."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT task_id FROM task_dependencies WHERE depends_on=?", (task_id,)
            ).fetchall()
        return [r["task_id"] for r in rows]

    def get_followups(self, task_id: int) -> list[int]:
        """Return the ids of the follow-up/rewrite tasks spawned from this task (child tasks
        whose followup_of points at it). A task with follow-ups is a superseded original whose
        remaining work continues in those sub-tasks."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT id FROM tasks WHERE followup_of=?", (task_id,)
            ).fetchall()
        return [r["id"] for r in rows]

    def add_dependencies(self, task_id: int, parent_ids: Iterable[int]) -> None:
        with self._lock, self._conn:
            for p in parent_ids:
                if p == task_id:
                    continue
                self._conn.execute(
                    "INSERT OR IGNORE INTO task_dependencies(task_id, depends_on) VALUES(?,?)", (task_id, int(p))
                )
            self._conn.commit()

    def replace_dependency_parent(self, task_id: int, old_parent_ids: Iterable[int], new_parent_ids: Iterable[int]) -> None:
        """Drop the given old parent dependencies and add the new ones in one transaction.

        Used when a failed task is replaced by rewrite sub-tasks: tasks that depended on the
        old task are re-pointed to its replacements (so they wait for the new work to verify).
        """
        old = [int(p) for p in old_parent_ids if int(p) != task_id]
        new = [int(p) for p in new_parent_ids if int(p) != task_id]
        with self._lock, self._conn:
            for o in old:
                self._conn.execute(
                    "DELETE FROM task_dependencies WHERE task_id=? AND depends_on=?", (task_id, o)
                )
            for n in new:
                self._conn.execute(
                    "INSERT OR IGNORE INTO task_dependencies(task_id, depends_on) VALUES(?,?)", (task_id, n)
                )
            self._conn.commit()

    def dependencies_satisfied(self, task_id: int) -> bool:
        """True if the task has no depends_on parents, or ALL of them are verified.

        A task only becomes claimable once every parent it depends on has been verified;
        a parent that is merely terminal (incomplete/removed) does NOT unblock it.
        """
        deps = self.get_dependencies(task_id)
        if not deps:
            return True
        marks = ",".join("?" * len(deps))
        with self._lock:
            rows = self._conn.execute(
                f"SELECT state FROM tasks WHERE id IN ({marks})", deps
            ).fetchall()
        if len(rows) != len(deps):
            return False  # a parent row is missing; it can never be verified
        return {r["state"] for r in rows} == {"verified"}

    def unsatisfiable(self, task_id: int, visited: set[int] | None = None) -> bool:
        """True if the task can never become runnable because at least one of its
        depends_on ancestors is permanently dead (incomplete, removed, or missing)."""
        if visited is None:
            visited = set()
        if task_id in visited:
            return False
        visited.add(task_id)

        deps = self.get_dependencies(task_id)
        if not deps:
            return False
        marks = ",".join("?" * len(deps))
        with self._lock:
            rows = self._conn.execute(
                f"SELECT id, state FROM tasks WHERE id IN ({marks})", deps
            ).fetchall()
        present = {r["id"]: r["state"] for r in rows}
        for p in deps:
            if p not in present:
                return True  # parent row deleted
            if present[p] in ("removed", "failed"):
                return True
            if present[p] == "queued" and self.unsatisfiable(p, visited):
                return True
        return False

    def get_dag_depths(self, valid_ids: set[int] | None = None) -> dict[int, int]:
        """Batch-compute DAG depth (0 for roots) for all tasks in a single query."""
        with self._lock:
            rows = self._conn.execute("SELECT task_id, depends_on FROM task_dependencies").fetchall()
        parents_map: dict[int, list[int]] = {}
        for r in rows:
            parents_map.setdefault(int(r["task_id"]), []).append(int(r["depends_on"]))
        return _compute_dag_depths(parents_map, valid_ids=valid_ids)

    def task_dag_depth(self, task_id: int) -> int:
        """Return the longest path length from any root task (0 for roots) in `task_dependencies`."""
        return self.get_dag_depths().get(int(task_id), 0)

    def get_dag_data(self) -> dict[str, Any]:
        """Return tasks, dependency edges, and DAG depths for dashboard visualization."""
        tasks = self.get_tasks()
        with self._lock:
            dep_rows = self._conn.execute("SELECT task_id, depends_on FROM task_dependencies").fetchall()
        parents_map: dict[int, list[int]] = {}
        edges: list[dict[str, int]] = []
        task_ids = {t.id for t in tasks}
        for r in dep_rows:
            cid, pid = int(r["task_id"]), int(r["depends_on"])
            parents_map.setdefault(cid, []).append(pid)
            if cid in task_ids and pid in task_ids:
                edges.append({"src": pid, "dst": cid})
        depths = _compute_dag_depths(parents_map, valid_ids=task_ids)
        nodes = [
            {
                "id": t.id,
                "title": t.title,
                "state": t.state,
                "agent_type": t.required_agent_type or "",
                "difficulty": t.difficulty,
                "priority": t.priority,
                "requeue_count": t.requeue_count,
                "depth": depths.get(t.id, 0),
                "parents": parents_map.get(t.id) or [],
            }
            for t in tasks
        ]
        return {"nodes": nodes, "edges": edges}

    def mark_children_generated(self, task_id: int) -> None:
        with self._lock, self._conn:
            self._conn.execute("UPDATE tasks SET children_generated=1 WHERE id=?", (task_id,))
            self._conn.commit()

    def ready_queued(self) -> list[Task]:
        """Queued tasks whose depends_on parents are all verified (claimable)."""
        return [t for t in self.get_tasks(["queued"]) if self.dependencies_satisfied(t.id)]

    def claim_next(
        self,
        agent_id: str,
        ttl_seconds: float = 240.0,
        allowed_types: Iterable[str] | None = None,
        allowed_difficulties: Iterable[str] | None = None,
    ) -> tuple[Task, str] | None:
        """Claim the highest-priority task an agent can work:
        a dependency-ready `queued` task, or a `running` task whose lease has lapsed
        (crash recovery/adoption). Optionally filtered by `allowed_types` and
        `allowed_difficulties`. Returns (task, prior_state)."""
        type_set = {str(x).strip().lower() for x in (allowed_types or []) if str(x).strip()}
        diff_set = {normalize_difficulty(str(x)) for x in (allowed_difficulties or []) if str(x).strip()}
        with self._lock:
            if self.get_run().status in ("paused", "ended", "answered", "budget_exhausted"):
                return None
            queued = self.ready_queued()
            expired = [t for t in self.get_tasks(["running"]) if self.lease_expired(t.lease_until)]
            candidates = queued + expired
            if type_set:
                candidates = [t for t in candidates if (t.required_agent_type or "research").strip().lower() in type_set]
            if diff_set:
                candidates = [t for t in candidates if normalize_difficulty(t.difficulty) in diff_set]
            if not candidates:
                return None
            candidates.sort(key=lambda t: (-t.priority, t.id))
            t = candidates[0]
            prior = t.state
            now = _now()
            with self._conn:
                self._conn.execute(
                    "UPDATE tasks SET state='running', lease_until=?, lease_owner=?, updated_at=? WHERE id=?",
                    (self._lease_expiry(ttl_seconds), agent_id, now, t.id),
                )
                self._conn.commit()
            claimed = self.get_task(t.id)
        self.audit.record(agent_id, t.id, prior, "running", detail="claimed")
        return claimed, prior

    def renew_lease(self, task_id: int, agent_id: str, ttl_seconds: float) -> bool:
        with self._lock:
            t = self.get_task(task_id)
            if not t or t.state != "running" or (t.lease_owner is not None and t.lease_owner != agent_id):
                return False
            with self._conn:
                self._conn.execute("UPDATE tasks SET lease_until=? WHERE id=?", (self._lease_expiry(ttl_seconds), task_id))
                self._conn.commit()
            return True

    def release_task(self, task_id: int, actor: str = "agent") -> Task | None:
        """Return a `running` task to `queued` and clear its lease (agent closed/crashed with unsubmitted work)."""
        with self._lock:
            t = self.get_task(task_id)
            if not t or t.state != "running":
                return t
            with self._conn:
                self._conn.execute(
                    "UPDATE tasks SET state='queued', lease_until=NULL, lease_owner=NULL, updated_at=? WHERE id=?",
                    (_now(), task_id),
                )
                self._conn.commit()
            released = self.get_task(task_id)
        self.audit.record(actor, task_id, "running", "queued", detail="released")
        return released

    def find_expired_running(self) -> list[Task]:
        return [t for t in self.get_tasks(["running"]) if self.lease_expired(t.lease_until)]

    def _reset_running_ids(self, ids: list[int], detail: str) -> list[int]:
        if not ids:
            return []
        marks = _placeholders(len(ids))
        now = _now()
        with self._lock, self._conn:
            self._conn.execute(
                f"UPDATE tasks SET state='queued', lease_until=NULL, lease_owner=NULL, updated_at=?"
                f" WHERE state='running' AND id IN ({marks})",
                (now, *ids),
            )
        for tid in ids:
            self.audit.record("orchestrator", tid, "running", "queued", detail=detail)
        return ids

    def reset_expired_running(self) -> list[int]:
        """Push only `running` tasks whose lease has expired back to `queued` (leaves live workers alone)."""
        return self._reset_running_ids([t.id for t in self.find_expired_running()], "expired-lease reset")

    def reset_stuck_running(self) -> list[int]:
        """Push all `running` tasks back to `queued` on orchestrator startup/restart."""
        return self._reset_running_ids([t.id for t in self.get_tasks(["running"])], "fresh-start reset")

    _UPDATABLE_TASK_FIELDS = frozenset({"result", "description", "resume_context", "priority", "difficulty"})

    def _update_task_field(self, task_id: int, column: str, value: Any) -> Task | None:
        if column not in self._UPDATABLE_TASK_FIELDS:
            raise ValueError(f"cannot update task field {column!r}")
        with self._lock, self._conn:
            self._conn.execute(f"UPDATE tasks SET {column}=?, updated_at=? WHERE id=?", (value, _now(), task_id))
        return self.get_task(task_id)

    def set_result(self, task_id: int, result: str) -> Task | None:
        return self._update_task_field(task_id, "result", result)

    def set_description(self, task_id: int, description: str) -> Task | None:
        return self._update_task_field(task_id, "description", description)

    def set_resume_context(self, task_id: int, resume_context: str) -> Task | None:
        return self._update_task_field(task_id, "resume_context", resume_context)

    def set_priority(self, task_id: int, priority: int) -> Task | None:
        return self._update_task_field(task_id, "priority", priority)

    def set_difficulty(self, task_id: int, difficulty: str) -> Task | None:
        return self._update_task_field(task_id, "difficulty", normalize_difficulty(difficulty))

    def delete_task(self, task_id: int) -> None:
        tid = int(task_id)
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM embeddings WHERE task_id=?", (tid,))
            self._conn.execute("DELETE FROM task_activity WHERE task_id=?", (tid,))
            self._conn.execute("DELETE FROM task_transcript WHERE task_id=?", (tid,))
            self._conn.execute("DELETE FROM artefacts WHERE task_id=?", (tid,))
            self._conn.execute("DELETE FROM task_verdicts WHERE task_id=?", (tid,))
            self._conn.execute("DELETE FROM task_usage WHERE task_id=?", (tid,))
            self._conn.execute("DELETE FROM task_dependencies WHERE task_id=?", (tid,))
            self._conn.execute("DELETE FROM kg_edges WHERE source_task_id=?", (tid,))
            self._conn.execute(
                "DELETE FROM kg_nodes WHERE source_task_id=? "
                "AND id NOT IN (SELECT src_id FROM kg_edges UNION SELECT dst_id FROM kg_edges)",
                (tid,),
            )
            self._conn.execute("DELETE FROM tasks WHERE id=?", (tid,))
            self._conn.commit()

    # ---- embeddings metainfo ----
    def register_embedding(self, task_id: int, chroma_id: str) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO embeddings(task_id,chroma_id) VALUES(?,?) ON CONFLICT(task_id) DO UPDATE SET chroma_id=excluded.chroma_id",
                (task_id, chroma_id),
            )
            self._conn.commit()

    def chroma_id_for_task(self, task_id: int) -> str | None:
        with self._lock:
            r = self._conn.execute("SELECT chroma_id FROM embeddings WHERE task_id=?", (task_id,)).fetchone()
            return r["chroma_id"] if r else None

    def forget_embedding(self, task_id: int) -> str | None:
        with self._lock, self._conn:
            r = self._conn.execute("SELECT chroma_id FROM embeddings WHERE task_id=?", (task_id,)).fetchone()
            if not r:
                return None
            self._conn.execute("DELETE FROM embeddings WHERE task_id=?", (task_id,))
            self._conn.commit()
        return r["chroma_id"]

    # ---- per-task activity (drill-down timeline) ----
    def add_activity(self, task_id: int, stage: str, message: str = "", detail: str = "") -> dict:
        row = {"id": 0, "ts": _now(), "stage": stage, "message": message, "detail": detail}
        with self._lock, self._conn:
            cur = self._conn.execute(
                "INSERT INTO task_activity(task_id,ts,stage,message,detail) VALUES(?,?,?,?,?)",
                (task_id, row["ts"], stage, message, detail),
            )
            row["id"] = cur.lastrowid or 0
            self._conn.commit()
        return row

    def get_activity(self, task_id: int, after_id: int = 0) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM task_activity WHERE task_id=? AND id>? ORDER BY id", (task_id, after_id)
            ).fetchall()
        return [dict(r) for r in rows]

    # ---- raw LLM transcript (drill-down) ----
    def append_transcript(self, task_id: int, delta: str, seq: int | None = None) -> None:
        if not delta:
            return
        with self._lock, self._conn:
            if seq is None:
                row = self._conn.execute(
                    "SELECT COALESCE(MAX(seq),0)+1 AS n FROM task_transcript WHERE task_id=?", (task_id,)
                ).fetchone()
                seq = row["n"]
            self._conn.execute(
                "INSERT INTO task_transcript(task_id,seq,ts,delta) VALUES(?,?,?,?)",
                (task_id, seq, _now(), delta),
            )
            self._conn.commit()

    def get_transcript(self, task_id: int, after_id: int = 0) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM task_transcript WHERE task_id=? AND id>? ORDER BY id", (task_id, after_id)
            ).fetchall()
        return [dict(r) for r in rows]

    def full_transcript(self, task_id: int) -> str:
        rows = self.get_transcript(task_id)
        return "".join(r["delta"] for r in rows)

    @staticmethod
    def _safe_artefact_name(name: str) -> str:
        """Normalize an artefact name, allowing safe relative subpaths (e.g. `plots/fig1.png`)."""
        from pathlib import PurePosixPath

        raw = str(name or "").replace("\\", "/").strip().lstrip("/")
        parts = [p for p in PurePosixPath(raw).parts if p not in ("", ".", "..", "/")]
        return "/".join(parts) if parts else "artefact"

    # ---- artefacts ----
    def save_artefact(self, task_id: int, name: str, content: str | bytes, kind: str, base_dir: str = ".", mime: str = "") -> dict:
        """Write `content` (text or binary bytes) to {base_dir}/task-{task_id}/{name} and register an artefact row."""
        name = self._safe_artefact_name(name)
        relpath = os.path.join(f"task-{task_id}", *name.split("/"))
        full = os.path.join(base_dir, relpath)
        os.makedirs(os.path.dirname(full), exist_ok=True)
        if isinstance(content, (bytes, bytearray)):
            with open(full, "wb") as fh:
                fh.write(bytes(content))
        else:
            data = content if isinstance(content, str) else str(content)
            with open(full, "w", encoding="utf-8") as fh:
                fh.write(data)
        size = os.path.getsize(full)
        if not mime:
            mime = _guess_mime(name, kind)
        with self._lock, self._conn:
            cur = self._conn.execute(
                "INSERT INTO artefacts(task_id,name,relpath,size,mime,kind,created_at) VALUES(?,?,?,?,?,?,?)",
                (task_id, name, relpath, size, mime, kind, _now()),
            )
            aid = cur.lastrowid or 0
            self._conn.commit()
        return {"id": aid, "task_id": task_id, "name": name, "relpath": relpath, "size": size, "mime": mime, "kind": kind}

    def get_artefacts(self, task_id: int) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM artefacts WHERE task_id=? ORDER BY id", (task_id,)
            ).fetchall()
        return [dict(r) for r in rows]

    def get_artefact(self, artefact_id: int) -> dict | None:
        with self._lock:
            r = self._conn.execute("SELECT * FROM artefacts WHERE id=?", (artefact_id,)).fetchone()
        return dict(r) if r else None

    def add_verdict(self, task_id: int, decision: str, note: str = "") -> dict:
        """Append a review decision to a task's verdict history."""
        row = {"id": 0, "ts": _now(), "decision": decision, "note": note}
        with self._lock, self._conn:
            cur = self._conn.execute(
                "INSERT INTO task_verdicts(task_id,ts,decision,note) VALUES(?,?,?,?)",
                (task_id, row["ts"], decision, note),
            )
            row["id"] = cur.lastrowid or 0
            self._conn.commit()
        return row

    def get_verdicts(self, task_id: int) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM task_verdicts WHERE task_id=? ORDER BY id", (task_id,)
            ).fetchall()
        return [dict(r) for r in rows]

    def count_requeues(self, task_id: int) -> int:
        """Number of times a task was requeued, i.e. 'requeued' review verdicts."""
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) AS n FROM task_verdicts WHERE task_id=? AND decision='requeued'", (task_id,)
            ).fetchone()
            return int(row["n"])

    def task_detail(self, task_id: int) -> dict | None:
        task = self.get_task(task_id)
        if not task:
            return None
        return {
            "task": _task_as_dict(task),
            "activity": self.get_activity(task_id),
            "verdicts": self.get_verdicts(task_id),
            "transcript": self.get_transcript(task_id),
            "artefacts": self.get_artefacts(task_id),
        }

    # ---- agents ----
    def register_agent(
        self,
        name: str,
        agent_type: str,
        pid: int | None = None,
        workdir: str = "",
        hostname: str = "",
        uid: str = "",
    ) -> Agent:
        """Insert a new agent or update an existing one, reusing its numeric id.

        Identity is matched by `uid` if given, otherwise by a non-empty `workdir`.
        This makes an agent restarted from the same run directory keep the same id.
        """
        with self._lock:
            existing = None
            if uid:
                r = self._conn.execute("SELECT * FROM agents WHERE uid=?", (uid,)).fetchone()
                if r:
                    existing = r
            if existing is None and workdir:
                r = self._conn.execute("SELECT * FROM agents WHERE workdir=?", (workdir,)).fetchone()
                if r:
                    existing = r
            if existing is not None:
                rowid = existing["id"]
                self._conn.execute(
                    "UPDATE agents SET name=?, agent_type=?, status=?, pid=?, uid=?, workdir=?, hostname=? WHERE id=?",
                    (name, agent_type, "idle", pid, uid or existing["uid"], workdir or existing["workdir"],
                     hostname or existing["hostname"], rowid),
                )
                self._conn.commit()
                return self._agent_from_row(self._conn.execute("SELECT * FROM agents WHERE id=?", (rowid,)).fetchone())
            cur = self._conn.execute(
                "INSERT INTO agents(name,agent_type,status,pid,uid,workdir,hostname,created_at) VALUES(?,?,?,?,?,?,?,?)",
                (name, agent_type, "idle", pid, uid or None, workdir or None, hostname or None, _now()),
            )
            aid = cur.lastrowid or 0
            self._conn.commit()
        return self.get_agent(aid) or Agent(id=aid, name=name, agent_type=agent_type)

    def set_agent_status(self, agent_id: int, status: str) -> None:
        with self._lock, self._conn:
            self._conn.execute("UPDATE agents SET status=? WHERE id=?", (status, agent_id))
            self._conn.commit()

    @staticmethod
    def _agent_from_row(r: sqlite3.Row) -> Agent:
        return Agent(
            id=r["id"], name=r["name"], agent_type=r["agent_type"], status=r["status"],
            pid=r["pid"], created_at=r["created_at"], uid=r["uid"] or "",
            workdir=r["workdir"] or "", hostname=r["hostname"] or "",
            last_seen=r["last_seen"] or "", status_message=r["status_message"] or "",
        )

    def _live_work_map(self) -> dict[str, dict]:
        """owner-key -> running-task info, for agents actually holding a live lease."""
        live: dict[str, dict] = {}
        with self._lock:
            rows = self._conn.execute(
                "SELECT lease_owner, required_agent_type, lease_until FROM tasks WHERE state='running'"
            ).fetchall()
        for r in rows:
            owner = r["lease_owner"]
            if owner and not self.lease_expired(r["lease_until"]):
                live.setdefault(owner, dict(r))
        return live

    @staticmethod
    def _apply_live_status(a: Agent, live: dict[str, dict]) -> Agent:
        cur = live.get(a.uid) or live.get(a.name)
        if cur:
            a.status = "working"
            a.current_type = cur.get("required_agent_type") or a.agent_type
        return a

    def get_agents(self) -> list[Agent]:
        live = self._live_work_map()
        with self._lock:
            rows = self._conn.execute("SELECT * FROM agents ORDER BY id").fetchall()
        return [self._apply_live_status(self._agent_from_row(r), live) for r in rows]

    def get_agent(self, agent_id: int) -> Agent | None:
        with self._lock:
            r = self._conn.execute("SELECT * FROM agents WHERE id=?", (agent_id,)).fetchone()
        if not r:
            return None
        return self._apply_live_status(self._agent_from_row(r), self._live_work_map())

    # ---- orchestrator liveness / activity ----
    def orchestrator_heartbeat(self, uid: str, status: str, message: str, detail: str = "") -> None:
        """Record an orchestrator heartbeat: refresh its agent row and append an activity line.

        A line is only appended when its message differs from the previous one, so routine
        liveness pulses (e.g. a per-tick "running") refresh `last_seen` without flooding the log.
        """
        now = _now()
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE agents SET last_seen=?, status_message=?, status=? WHERE uid=? AND agent_type='orchestrator'",
                (now, message, status, uid),
            )
            last = self._conn.execute(
                "SELECT message FROM orchestrator_activity ORDER BY id DESC LIMIT 1"
            ).fetchone()
            if last is None or last["message"] != message:
                self._conn.execute(
                    "INSERT INTO orchestrator_activity(ts, level, message, detail) VALUES(?,?,?,?)",
                    (now, status, message, detail),
                )
            self._conn.execute(
                "DELETE FROM orchestrator_activity WHERE id NOT IN "
                "(SELECT id FROM orchestrator_activity ORDER BY id DESC LIMIT 500)"
            )
            self._conn.commit()

    def get_orchestrator(self, stale_seconds: float = 60.0) -> dict | None:
        """The orchestrator agent dict plus a derived liveness status (active|stale|stopped)."""
        with self._lock:
            r = self._conn.execute(
                "SELECT * FROM agents WHERE agent_type='orchestrator' ORDER BY id DESC LIMIT 1"
            ).fetchone()
        if not r:
            return None
        a = self._agent_from_row(r)
        status, seconds = "active", 0.0
        if a.last_seen:
            try:
                age = datetime.now(timezone.utc) - datetime.fromisoformat(a.last_seen)
                seconds = max(0.0, age.total_seconds())
                if seconds > stale_seconds:
                    status = "stale"
            except (TypeError, ValueError):
                status = "stale"
        else:
            status = "stopped"
        return {
            "id": a.id, "uid": a.uid, "name": a.name, "agent_type": a.agent_type,
            "pid": a.pid, "workdir": a.workdir, "hostname": a.hostname,
            "status": status, "last_seen": a.last_seen, "status_message": a.status_message,
            "age_seconds": seconds, "stale_seconds": stale_seconds,
        }

    def get_orchestrator_activity(self, limit: int = 200) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT ts, level, message, detail FROM orchestrator_activity ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [{"ts": r["ts"], "level": r["level"], "message": r["message"], "detail": r["detail"]} for r in reversed(rows)]

    def get_recent_issues(self, limit: int = 20) -> list[dict[str, Any]]:
        """Return recent retries, errors, nudges, and requeued/failed verdicts for dashboard observability."""
        with self._lock:
            act_rows = self._conn.execute(
                "SELECT a.ts, a.task_id, t.title, a.stage AS kind, a.message AS note "
                "FROM task_activity a LEFT JOIN tasks t ON t.id = a.task_id "
                "WHERE a.stage IN ('retry', 'error', 'nudge', 'stopped') "
                "ORDER BY a.id DESC LIMIT ?",
                (limit,),
            ).fetchall()
            verd_rows = self._conn.execute(
                "SELECT v.ts, v.task_id, t.title, v.decision AS kind, v.note "
                "FROM task_verdicts v LEFT JOIN tasks t ON t.id = v.task_id "
                "WHERE v.decision IN ('requeued', 'failed') "
                "ORDER BY v.id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        combined = [dict(r) for r in act_rows] + [dict(r) for r in verd_rows]
        combined.sort(key=lambda x: str(x.get("ts") or ""), reverse=True)
        return combined[:limit]

    def get_last_activity_map(self, task_ids: Iterable[int]) -> dict[int, str]:
        """Return {task_id: latest task_activity.ts} for the requested task IDs."""
        ids = [int(i) for i in task_ids]
        if not ids:
            return {}
        marks = ",".join("?" * len(ids))
        with self._lock:
            rows = self._conn.execute(
                f"SELECT task_id, MAX(ts) AS last_ts FROM task_activity WHERE task_id IN ({marks}) GROUP BY task_id",
                ids,
            ).fetchall()
        return {int(r["task_id"]): str(r["last_ts"] or "") for r in rows}

    def get_agent_claim_stats(self) -> dict[str, dict[str, Any]]:
        """Return per-agent-name claim counts and most recent claimed task info from task_activity."""
        import re

        with self._lock:
            rows = self._conn.execute(
                "SELECT task_id, ts, message, detail FROM task_activity WHERE stage='claim' ORDER BY id ASC"
            ).fetchall()
        stats: dict[str, dict[str, Any]] = {}
        for r in rows:
            msg = str(r["message"] or "")
            idx = msg.find(" claimed task")
            if idx <= 0:
                continue
            name = msg[:idx].strip()
            if not name:
                continue
            m_model = re.search(r"model=([^\s\)]+)", msg)
            entry = stats.setdefault(
                name,
                {"claims": 0, "last_task_id": None, "last_task_title": "", "last_ts": "", "last_model": ""},
            )
            entry["claims"] += 1
            entry["last_task_id"] = int(r["task_id"])
            entry["last_task_title"] = str(r["detail"] or "")
            entry["last_ts"] = str(r["ts"] or "")
            if m_model:
                entry["last_model"] = m_model.group(1)
        return stats

    def get_completed_task_durations(self) -> list[float]:
        """Estimate per-task execution durations (seconds) from claim -> result activity timestamps."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT task_id, "
                "MAX(CASE WHEN stage='claim' THEN ts END) AS claim_ts, "
                "MAX(CASE WHEN stage='result' THEN ts END) AS res_ts "
                "FROM task_activity WHERE stage IN ('claim', 'result') GROUP BY task_id"
            ).fetchall()
        out: list[float] = []
        for r in rows:
            c_ts, r_ts = r["claim_ts"], r["res_ts"]
            if not c_ts or not r_ts:
                continue
            try:
                dt = (datetime.fromisoformat(r_ts) - datetime.fromisoformat(c_ts)).total_seconds()
                if dt >= 0:
                    out.append(dt)
            except (TypeError, ValueError):
                pass
        return out

    def get_skill_usage(self) -> list[dict[str, Any]]:
        """Aggregate on-demand skill loads (`stage='skill'`) from task_activity.

        Returns a list of `{skill, loads, task_ids}` sorted by load count descending.
        """
        with self._lock:
            rows = self._conn.execute(
                "SELECT task_id, detail, message FROM task_activity WHERE stage='skill' ORDER BY id ASC"
            ).fetchall()
        agg: dict[str, dict[str, Any]] = {}
        for r in rows:
            name = str(r["detail"] or "").strip()
            if not name:
                msg = str(r["message"] or "")
                m = re.search(r"loaded skill '([^']+)'", msg)
                if m:
                    name = m.group(1).strip()
            if not name:
                continue
            entry = agg.setdefault(name, {"skill": name, "loads": 0, "task_ids": set()})
            entry["loads"] += 1
            entry["task_ids"].add(int(r["task_id"]))
        return [
            {"skill": d["skill"], "loads": d["loads"], "task_ids": sorted(d["task_ids"])}
            for d in sorted(agg.values(), key=lambda x: (-x["loads"], x["skill"]))
        ]

    # ---- Research Knowledge Graph (delegated to KnowledgeGraphStore) ----
    def upsert_kg_node(
        self,
        name: str,
        kind: str,
        summary: str = "",
        metadata: dict[str, Any] | None = None,
        source_task_id: int | None = None,
    ) -> dict[str, Any]:
        return self._kg.upsert_node(name, kind, summary=summary, metadata=metadata, source_task_id=source_task_id)

    def upsert_kg_edge(
        self,
        src_name: str,
        src_kind: str,
        relation: str,
        dst_name: str,
        dst_kind: str,
        detail: str = "",
        source_task_id: int | None = None,
    ) -> dict[str, Any] | None:
        return self._kg.upsert_edge(
            src_name, src_kind, relation, dst_name, dst_kind, detail=detail, source_task_id=source_task_id
        )

    def ingest_kg_payload(self, task_id: int, payload: dict[str, Any]) -> dict[str, int]:
        return self._kg.ingest_payload(task_id, payload)

    def delete_kg_for_task(self, task_id: int) -> None:
        self._kg.delete_for_task(task_id)

    def kg_stats(self) -> dict[str, Any]:
        return self._kg.stats()

    def query_kg(
        self,
        query: str = "",
        kind: str = "",
        task_id: int | None = None,
        limit: int = 25,
        *,
        src_kind: str = "",
        relation: str = "",
        dst_kind: str = "",
        hops: int = 1,
    ) -> dict[str, Any]:
        return self._kg.query(
            query=query,
            kind=kind,
            task_id=task_id,
            limit=limit,
            src_kind=src_kind,
            relation=relation,
            dst_kind=dst_kind,
            hops=hops,
        )

    def find_kg_paths(
        self,
        source: str,
        target: str,
        *,
        max_hops: int = 4,
        limit: int = 8,
    ) -> dict[str, Any]:
        return self._kg.find_paths(source, target, max_hops=max_hops, limit=limit)

    def kg_cross_task_bridges(self, limit: int = 12, *, max_hops: int = 2) -> dict[str, Any]:
        return self._kg.cross_task_bridges(limit=limit, max_hops=max_hops)

    def kg_canonical_nodes(self, limit: int = 50) -> list[dict[str, Any]]:
        return self._kg.list_canonical_nodes(limit=limit)

    def get_task_grouping_signals(self, task_ids: Iterable[int]) -> dict[str, Any]:
        """Return DAG parent edges (`depends_on` + `followup_of`) and weighted KG entity affinities per task."""
        id_set = {int(i) for i in task_ids}
        if not id_set:
            return {"parents": {}, "kg_entities": {}}
        id_list = sorted(id_set)
        marks = _placeholders(len(id_list))
        parents: dict[int, list[int]] = {tid: [] for tid in id_list}
        kg_entities: dict[int, dict[int, int]] = {tid: {} for tid in id_list}

        with self._lock:
            dep_rows = self._conn.execute(
                f"SELECT task_id, depends_on FROM task_dependencies WHERE task_id IN ({marks})",
                tuple(id_list),
            ).fetchall()
            fu_rows = self._conn.execute(
                f"SELECT id, followup_of FROM tasks WHERE id IN ({marks}) AND followup_of IS NOT NULL",
                tuple(id_list),
            ).fetchall()
            node_rows = self._conn.execute(
                f"SELECT id, kind, source_task_id FROM kg_nodes WHERE source_task_id IN ({marks})",
                tuple(id_list),
            ).fetchall()
            edge_rows = self._conn.execute(
                f"SELECT src_id, dst_id, relation, source_task_id FROM kg_edges WHERE source_task_id IN ({marks})",
                tuple(id_list),
            ).fetchall()

        for r in dep_rows:
            tid, pid = int(r["task_id"]), int(r["depends_on"])
            if pid in id_set and pid != tid and pid not in parents[tid]:
                parents[tid].append(pid)
        for r in fu_rows:
            tid, pid = int(r["id"]), int(r["followup_of"])
            if pid in id_set and pid != tid and pid not in parents[tid]:
                parents[tid].append(pid)

        _kind_w = {"Theorem": 2, "Algorithm": 2, "Experiment": 2, "Assumption": 1, "Symbol": 1}
        for r in node_rows:
            tid = int(r["source_task_id"])
            w = _kind_w.get(str(r["kind"] or ""), 1)
            nid = int(r["id"])
            kg_entities[tid][nid] = max(kg_entities[tid].get(nid, 0), w)
        for r in edge_rows:
            tid = int(r["source_task_id"])
            rel = str(r["relation"] or "").upper()
            w = 4 if rel == "CONTRADICTS" else 2
            for nid in (int(r["src_id"]), int(r["dst_id"])):
                kg_entities[tid][nid] = max(kg_entities[tid].get(nid, 0), w)

        return {"parents": parents, "kg_entities": kg_entities}

    def get_kg_graph(
        self,
        query: str = "",
        kind: str = "",
        limit: int = 140,
        *,
        src_kind: str = "",
        relation: str = "",
        dst_kind: str = "",
    ) -> dict[str, Any]:
        return self._kg.get_graph(
            query=query,
            kind=kind,
            limit=limit,
            src_kind=src_kind,
            relation=relation,
            dst_kind=dst_kind,
        )

    @staticmethod
    def _row_to_task(r: sqlite3.Row) -> Task:
        return Task(
            id=r["id"],
            title=r["title"],
            description=r["description"],
            result=r["result"],
            required_agent_type=r["required_agent_type"],
            difficulty=normalize_difficulty(r["difficulty"]) if "difficulty" in r.keys() else DEFAULT_DIFFICULTY,
            priority=r["priority"],
            state=r["state"],
            created_by=r["created_by"],
            created_at=r["created_at"],
            updated_at=r["updated_at"],
            lease_until=r["lease_until"],
            lease_owner=r["lease_owner"],
            followup_of=r["followup_of"],
            followup_depth=r["followup_depth"] or 0,
            requeue_count=r["requeue_count"] or 0,
            resume_context=r["resume_context"] or "",
            children_generated=r["children_generated"] or 0,
        )

    def close(self) -> None:
        with self._lock:
            self._conn.close()