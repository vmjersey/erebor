"""SQLite-backed store: tasks, agents, run/counter state, and the task state machine."""
from __future__ import annotations

import os
import sqlite3
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

from ..config import DEFAULT_DIFFICULTY, RESUME_CONTEXT_CHARS, EREBOR_STATES, normalize_difficulty
from ..logging import AuditLog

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


@dataclass
class RunState:
    question: str = ""
    status: str = "idle"  # idle | running | paused | answered | ended | budget_exhausted
    final_report: str | None = None
    final_paper: str | None = None
    started_at: str | None = None
    awaiting_steering: bool = False
    expand_request: int = 0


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

    def _create_schema(self) -> None:
        with self._lock:
            c = self._conn
            c.executescript(
                """
                CREATE TABLE IF NOT EXISTS tasks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL,
                    description TEXT NOT NULL,
                    result TEXT,
                    required_agent_type TEXT,
                    difficulty TEXT NOT NULL DEFAULT 'medium',
                    priority INTEGER DEFAULT 0,
                    state TEXT NOT NULL DEFAULT 'proposed',
                    created_by TEXT,
                    created_at TEXT,
                    updated_at TEXT,
                    lease_until TEXT,
                    lease_owner TEXT,
                    followup_of INTEGER,
                    followup_depth INTEGER DEFAULT 0,
                    final_retry INTEGER DEFAULT 0,
                    requeue_count INTEGER DEFAULT 0,
                    resume_context TEXT,
                    children_generated INTEGER DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS agents (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT,
                    agent_type TEXT,
                    status TEXT DEFAULT 'idle',
                    pid INTEGER,
                    uid TEXT,
                    workdir TEXT,
                    hostname TEXT,
                    created_at TEXT,
                    last_seen TEXT,
                    status_message TEXT
                );
                CREATE UNIQUE INDEX IF NOT EXISTS idx_agents_uid ON agents(uid);
                CREATE TABLE IF NOT EXISTS orchestrator_activity (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts TEXT,
                    level TEXT,
                    message TEXT,
                    detail TEXT
                );
                CREATE TABLE IF NOT EXISTS run_state (
                    key TEXT PRIMARY KEY,
                    value TEXT
                );
                CREATE TABLE IF NOT EXISTS counters (
                    key TEXT PRIMARY KEY,
                    value REAL
                );
                CREATE TABLE IF NOT EXISTS task_usage (
                    task_id INTEGER NOT NULL,
                    model TEXT NOT NULL DEFAULT '',
                    tokens_in INTEGER DEFAULT 0,
                    tokens_out INTEGER DEFAULT 0,
                    cost REAL DEFAULT 0,
                    PRIMARY KEY (task_id, model)
                );
                CREATE TABLE IF NOT EXISTS embeddings (
                    task_id INTEGER PRIMARY KEY,
                    chroma_id TEXT
                );
                CREATE TABLE IF NOT EXISTS task_activity (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    task_id INTEGER NOT NULL,
                    ts TEXT,
                    stage TEXT,
                    message TEXT,
                    detail TEXT
                );
                CREATE TABLE IF NOT EXISTS task_transcript (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    task_id INTEGER NOT NULL,
                    seq INTEGER,
                    ts TEXT,
                    delta TEXT
                );
                CREATE TABLE IF NOT EXISTS artefacts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    task_id INTEGER NOT NULL,
                    name TEXT,
                    relpath TEXT,
                    size INTEGER DEFAULT 0,
                    mime TEXT,
                    kind TEXT,
                    created_at TEXT
                );
                CREATE TABLE IF NOT EXISTS task_verdicts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    task_id INTEGER NOT NULL,
                    ts TEXT,
                    decision TEXT,
                    note TEXT
                );
                CREATE TABLE IF NOT EXISTS task_dependencies (
                    task_id INTEGER NOT NULL,
                    depends_on INTEGER NOT NULL,
                    PRIMARY KEY (task_id, depends_on)
                );
                CREATE INDEX IF NOT EXISTS idx_task_deps_child ON task_dependencies(depends_on);
                CREATE TABLE IF NOT EXISTS kg_nodes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    norm_name TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    summary TEXT NOT NULL DEFAULT '',
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    source_task_id INTEGER,
                    created_at TEXT,
                    updated_at TEXT,
                    UNIQUE(norm_name, kind)
                );
                CREATE INDEX IF NOT EXISTS idx_kg_nodes_kind ON kg_nodes(kind);
                CREATE INDEX IF NOT EXISTS idx_kg_nodes_task ON kg_nodes(source_task_id);
                CREATE TABLE IF NOT EXISTS kg_edges (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    src_id INTEGER NOT NULL,
                    relation TEXT NOT NULL,
                    dst_id INTEGER NOT NULL,
                    detail TEXT NOT NULL DEFAULT '',
                    source_task_id INTEGER,
                    created_at TEXT,
                    UNIQUE(src_id, relation, dst_id)
                );
                CREATE INDEX IF NOT EXISTS idx_kg_edges_src ON kg_edges(src_id);
                CREATE INDEX IF NOT EXISTS idx_kg_edges_dst ON kg_edges(dst_id);
                CREATE INDEX IF NOT EXISTS idx_kg_edges_task ON kg_edges(source_task_id);
                """
            )
            self._conn.commit()
        self._migrate()

    def _migrate(self) -> None:
        """Add columns introduced after first release to pre-existing databases."""
        with self._lock:
            tcols = {r[1] for r in self._conn.execute("PRAGMA table_info(tasks)")}
            if "lease_until" not in tcols:
                self._conn.execute("ALTER TABLE tasks ADD COLUMN lease_until TEXT")
            if "lease_owner" not in tcols:
                self._conn.execute("ALTER TABLE tasks ADD COLUMN lease_owner TEXT")
            if "followup_of" not in tcols:
                self._conn.execute("ALTER TABLE tasks ADD COLUMN followup_of INTEGER")
            if "followup_depth" not in tcols:
                self._conn.execute("ALTER TABLE tasks ADD COLUMN followup_depth INTEGER DEFAULT 0")
            if "final_retry" not in tcols:
                self._conn.execute("ALTER TABLE tasks ADD COLUMN final_retry INTEGER DEFAULT 0")
            if "requeue_count" not in tcols:
                self._conn.execute("ALTER TABLE tasks ADD COLUMN requeue_count INTEGER DEFAULT 0")
            if "resume_context" not in tcols:
                self._conn.execute("ALTER TABLE tasks ADD COLUMN resume_context TEXT")
            if "children_generated" not in tcols:
                self._conn.execute("ALTER TABLE tasks ADD COLUMN children_generated INTEGER DEFAULT 0")
            if "difficulty" not in tcols:
                self._conn.execute("ALTER TABLE tasks ADD COLUMN difficulty TEXT NOT NULL DEFAULT 'medium'")
            # Backfill requeue count for tasks created before the column existed, from the
            # accumulated "requeued" review verdicts (so legacy tasks honor the new cap).
            self._conn.execute(
                "UPDATE tasks SET requeue_count = "
                "(SELECT COUNT(*) FROM task_verdicts v WHERE v.task_id = tasks.id AND v.decision='requeued') "
                "WHERE requeue_count == 0"
            )
            # Backfill follow-up depth for tasks created before this column existed, using the
            # number of "[incomplete] " title prefixes (so legacy chains count toward the cap).
            self._conn.execute(
                "UPDATE tasks SET followup_depth = "
                "((LENGTH(title) - LENGTH(REPLACE(title, '[incomplete] ', ''))) / LENGTH('[incomplete] ')) "
                "WHERE followup_depth == 0 AND title LIKE '[incomplete] %'"
            )
            # Migrate any legacy `incomplete` tasks from older DBs back to `queued`.
            self._conn.execute(
                "UPDATE tasks SET state='queued', lease_until=NULL, lease_owner=NULL WHERE state='incomplete'"
            )
            acols = {r[1] for r in self._conn.execute("PRAGMA table_info(agents)")}
            if "uid" not in acols:
                self._conn.execute("ALTER TABLE agents ADD COLUMN uid TEXT")
            if "workdir" not in acols:
                self._conn.execute("ALTER TABLE agents ADD COLUMN workdir TEXT")
            if "hostname" not in acols:
                self._conn.execute("ALTER TABLE agents ADD COLUMN hostname TEXT")
            if "last_seen" not in acols:
                self._conn.execute("ALTER TABLE agents ADD COLUMN last_seen TEXT")
            if "status_message" not in acols:
                self._conn.execute("ALTER TABLE agents ADD COLUMN status_message TEXT")
            if "workdir" not in acols or "uid" not in acols:
                self._conn.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_agents_uid ON agents(uid)")
            self._conn.commit()

    def get_completed_unverified(self, older_than_seconds: float = 60.0) -> list[Task]:
        """Tasks still in `completed` that were last updated more than `older_than_seconds` ago
        (i.e. likely awaiting/blocked on the orchestrator's verification)."""
        now = datetime.now(timezone.utc)
        out: list[Task] = []
        for r in self._conn.execute("SELECT * FROM tasks WHERE state='completed'"):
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
        )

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

    def save_paper(self, paper: str) -> RunState:
        """Persist a generated research paper in run_state."""
        with self._lock:
            rs = self.get_run()
            rs.final_paper = paper.strip() or None
            self.set_run(rs)
            return rs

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

    def pause_run(self) -> tuple[bool, RunState]:
        """Soft-pause a running run (blocks new claims & orchestrator ticks; running tasks finish naturally)."""
        with self._lock:
            rs = self.get_run()
            if rs.status != "running":
                return False, rs
            rs.status = "paused"
            self.set_run(rs)
            return True, rs

    def resume_or_start_run(self) -> tuple[bool, RunState]:
        """Resume a `paused` run or start an `idle` run that already has a question."""
        with self._lock:
            rs = self.get_run()
            if rs.status == "paused":
                rs.status = "running"
                rs.started_at = rs.started_at or _now()
                self.set_run(rs)
                return True, rs
            if rs.status == "idle" and (rs.question or "").strip():
                rs.status = "running"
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
        assert state in EREBOR_STATES, f"invalid state {state}"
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
        if states:
            marks = ",".join("?" * len(list(states)))
            q += f" WHERE state IN ({marks})"
            params += list(states)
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

    def task_dag_depth(self, task_id: int) -> int:
        """Return the longest path length from any root task (0 for roots) in `task_dependencies`."""
        with self._lock:
            rows = self._conn.execute("SELECT task_id, depends_on FROM task_dependencies").fetchall()
        parents_map: dict[int, list[int]] = {}
        for r in rows:
            parents_map.setdefault(int(r["task_id"]), []).append(int(r["depends_on"]))
        memo: dict[int, int] = {}

        def _depth(tid: int, stack: set[int]) -> int:
            if tid in memo:
                return memo[tid]
            if tid in stack:
                return 0
            ps = parents_map.get(tid) or []
            if not ps:
                memo[tid] = 0
                return 0
            stack.add(tid)
            d = 1 + max(_depth(p, stack) for p in ps)
            stack.remove(tid)
            memo[tid] = d
            return d

        return _depth(int(task_id), set())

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
        memo: dict[int, int] = {}

        def _depth(tid: int, stack: set[int]) -> int:
            if tid in memo:
                return memo[tid]
            if tid in stack:
                return 0
            ps = [p for p in (parents_map.get(tid) or []) if p in task_ids]
            if not ps:
                memo[tid] = 0
                return 0
            stack.add(tid)
            d = 1 + max(_depth(p, stack) for p in ps)
            stack.remove(tid)
            memo[tid] = d
            return d

        nodes = [
            {
                "id": t.id,
                "title": t.title,
                "state": t.state,
                "agent_type": t.required_agent_type or "",
                "difficulty": t.difficulty,
                "priority": t.priority,
                "requeue_count": t.requeue_count,
                "depth": _depth(t.id, set()),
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

    def reset_expired_running(self) -> list[int]:
        """Push only `running` tasks whose lease has expired back to `queued` (leaves live workers alone)."""
        ids = [t.id for t in self.find_expired_running()]
        if not ids:
            return []
        marks = ",".join("?" * len(ids))
        now = _now()
        with self._lock, self._conn:
            self._conn.execute(
                f"UPDATE tasks SET state='queued', lease_until=NULL, lease_owner=NULL, updated_at=?"
                f" WHERE state='running' AND id IN ({marks})",
                (now, *ids),
            )
            self._conn.commit()
        for tid in ids:
            self.audit.record("orchestrator", tid, "running", "queued", detail="expired-lease reset")
        return ids

    def reset_stuck_running(self) -> list[int]:
        """Push all `running` tasks back to `queued` on orchestrator startup/restart."""
        ids = [t.id for t in self.get_tasks(["running"])]
        if not ids:
            return []
        marks = ",".join("?" * len(ids))
        now = _now()
        with self._lock, self._conn:
            self._conn.execute(
                f"UPDATE tasks SET state='queued', lease_until=NULL, lease_owner=NULL, updated_at=?"
                f" WHERE state='running' AND id IN ({marks})",
                (now, *ids),
            )
            self._conn.commit()
        for tid in ids:
            self.audit.record("orchestrator", tid, "running", "queued", detail="fresh-start reset")
        return ids

    def set_result(self, task_id: int, result: str) -> Task | None:
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE tasks SET result=?, updated_at=? WHERE id=?", (result, _now(), task_id)
            )
            self._conn.commit()
        return self.get_task(task_id)

    def set_description(self, task_id: int, description: str) -> Task | None:
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE tasks SET description=?, updated_at=? WHERE id=?", (description, _now(), task_id)
            )
            self._conn.commit()
        return self.get_task(task_id)

    def set_resume_context(self, task_id: int, resume_context: str) -> Task | None:
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE tasks SET resume_context=?, updated_at=? WHERE id=?", (resume_context, _now(), task_id)
            )
            self._conn.commit()
        return self.get_task(task_id)

    def set_priority(self, task_id: int, priority: int) -> Task | None:
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE tasks SET priority=?, updated_at=? WHERE id=?", (priority, _now(), task_id)
            )
            self._conn.commit()
        return self.get_task(task_id)

    def set_difficulty(self, task_id: int, difficulty: str) -> Task | None:
        norm_diff = normalize_difficulty(difficulty)
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE tasks SET difficulty=?, updated_at=? WHERE id=?", (norm_diff, _now(), task_id)
            )
            self._conn.commit()
        return self.get_task(task_id)

    def delete_task(self, task_id: int) -> None:
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM embeddings WHERE task_id=?", (task_id,))
            self._conn.execute("DELETE FROM task_activity WHERE task_id=?", (task_id,))
            self._conn.execute("DELETE FROM task_transcript WHERE task_id=?", (task_id,))
            self._conn.execute("DELETE FROM artefacts WHERE task_id=?", (task_id,))
            self._conn.execute("DELETE FROM task_verdicts WHERE task_id=?", (task_id,))
            self._conn.execute("DELETE FROM task_usage WHERE task_id=?", (task_id,))
            self._conn.execute("DELETE FROM task_dependencies WHERE task_id=?", (task_id,))
            self._conn.execute("DELETE FROM tasks WHERE id=?", (task_id,))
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

    # ---- Research Knowledge Graph (verified entities & typed relations) ----
    def upsert_kg_node(
        self,
        name: str,
        kind: str,
        summary: str = "",
        metadata: dict[str, Any] | None = None,
        source_task_id: int | None = None,
    ) -> dict[str, Any]:
        import json
        from .kg import normalize_entity_name, normalize_node_kind

        clean_name = " ".join(str(name or "").split())[:120]
        if not clean_name:
            raise ValueError("kg node name cannot be empty")
        k = normalize_node_kind(kind)
        norm = normalize_entity_name(clean_name, kind=k)
        summ = " ".join(str(summary or "").split())[:300]
        now = _now()
        meta_json = json.dumps(metadata or {}, default=str)
        with self._lock:
            existing = self._conn.execute(
                "SELECT * FROM kg_nodes WHERE norm_name=? AND kind=?",
                (norm, k),
            ).fetchone()
            if existing:
                # Keep the richer summary if the new one is empty; preserve original creator task_id
                new_summ = summ if summ else (existing["summary"] or "")
                new_meta = meta_json if metadata else (existing["metadata_json"] or "{}")
                new_tid = existing["source_task_id"] if existing["source_task_id"] is not None else (int(source_task_id) if source_task_id is not None else None)
                self._conn.execute(
                    "UPDATE kg_nodes SET name=?, summary=?, metadata_json=?, source_task_id=?, updated_at=? WHERE id=?",
                    (clean_name, new_summ, new_meta, new_tid, now, existing["id"]),
                )
                self._conn.commit()
                nid = int(existing["id"])
            else:
                cur = self._conn.execute(
                    "INSERT INTO kg_nodes(name, norm_name, kind, summary, metadata_json, source_task_id, created_at, updated_at) "
                    "VALUES(?,?,?,?,?,?,?,?)",
                    (clean_name, norm, k, summ, meta_json, source_task_id, now, now),
                )
                self._conn.commit()
                nid = int(cur.lastrowid)
            row = self._conn.execute("SELECT * FROM kg_nodes WHERE id=?", (nid,)).fetchone()
        return self._kg_node_dict(row)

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
        from .kg import normalize_entity_name, normalize_relation

        if not src_name.strip() or not dst_name.strip():
            return None
        if normalize_entity_name(src_name) == normalize_entity_name(dst_name):
            return None
        src_node = self.upsert_kg_node(src_name, src_kind, source_task_id=source_task_id)
        dst_node = self.upsert_kg_node(dst_name, dst_kind, source_task_id=source_task_id)
        rel = normalize_relation(relation)
        det = " ".join(str(detail or "").split())[:180]
        now = _now()
        with self._lock:
            existing = self._conn.execute(
                "SELECT id, detail FROM kg_edges WHERE src_id=? AND relation=? AND dst_id=?",
                (src_node["id"], rel, dst_node["id"]),
            ).fetchone()
            if existing:
                if det and not existing["detail"]:
                    self._conn.execute("UPDATE kg_edges SET detail=? WHERE id=?", (det, existing["id"]))
                    self._conn.commit()
                eid = int(existing["id"])
            else:
                cur = self._conn.execute(
                    "INSERT INTO kg_edges(src_id, relation, dst_id, detail, source_task_id, created_at) VALUES(?,?,?,?,?,?)",
                    (src_node["id"], rel, dst_node["id"], det, source_task_id, now),
                )
                self._conn.commit()
                eid = int(cur.lastrowid)
        return {
            "id": eid,
            "src_id": src_node["id"],
            "src": src_node["name"],
            "src_kind": src_node["kind"],
            "relation": rel,
            "dst_id": dst_node["id"],
            "dst": dst_node["name"],
            "dst_kind": dst_node["kind"],
            "detail": det,
            "source_task_id": source_task_id,
        }

    def ingest_kg_payload(self, task_id: int, payload: dict[str, Any]) -> dict[str, int]:
        """Upsert extracted nodes & edges for a verified task; returns counts."""
        n_nodes = 0
        n_edges = 0
        for raw in (payload or {}).get("nodes") or []:
            try:
                self.upsert_kg_node(
                    raw.get("name", ""),
                    raw.get("kind", "Symbol"),
                    summary=raw.get("summary", ""),
                    metadata=raw.get("metadata"),
                    source_task_id=task_id,
                )
                n_nodes += 1
            except Exception:  # noqa: BLE001
                continue
        for raw in (payload or {}).get("edges") or []:
            try:
                e = self.upsert_kg_edge(
                    raw.get("src", ""),
                    raw.get("src_kind", "Symbol"),
                    raw.get("relation", "DEFINES"),
                    raw.get("dst", ""),
                    raw.get("dst_kind", "Symbol"),
                    detail=raw.get("detail", ""),
                    source_task_id=task_id,
                )
                if e is not None:
                    n_edges += 1
            except Exception:  # noqa: BLE001
                continue
        return {"nodes": n_nodes, "edges": n_edges}

    def delete_kg_for_task(self, task_id: int) -> None:
        """Remove KG edges/nodes sourced solely from `task_id` (used on requeue/fail)."""
        with self._lock:
            self._conn.execute("DELETE FROM kg_edges WHERE source_task_id=?", (int(task_id),))
            # Delete nodes sourced from this task that no remaining edge references
            self._conn.execute(
                "DELETE FROM kg_nodes WHERE source_task_id=? "
                "AND id NOT IN (SELECT src_id FROM kg_edges UNION SELECT dst_id FROM kg_edges)",
                (int(task_id),),
            )
            self._conn.commit()

    def kg_stats(self) -> dict[str, Any]:
        with self._lock:
            n_nodes = int(self._conn.execute("SELECT COUNT(*) FROM kg_nodes").fetchone()[0])
            n_edges = int(self._conn.execute("SELECT COUNT(*) FROM kg_edges").fetchone()[0])
            rows = self._conn.execute("SELECT kind, COUNT(*) AS cnt FROM kg_nodes GROUP BY kind").fetchall()
        by_kind = {str(r["kind"]): int(r["cnt"]) for r in rows}
        return {"nodes": n_nodes, "edges": n_edges, "by_kind": by_kind}

    def query_kg(
        self,
        query: str = "",
        kind: str = "",
        task_id: int | None = None,
        limit: int = 25,
    ) -> dict[str, Any]:
        """Query verified KG nodes with 1-hop incoming/outgoing typed edges attached."""
        lim = max(1, min(100, int(limit or 25)))
        clauses: list[str] = []
        params: list[Any] = []
        if (kind or "").strip():
            clauses.append("LOWER(kind) = ?")
            params.append(kind.strip().lower())
        if task_id is not None:
            clauses.append("source_task_id = ?")
            params.append(int(task_id))
        q_clean = (query or "").strip().lower()
        tokens = [tok for tok in q_clean.split() if len(tok) >= 2][:10] if q_clean else []
        if q_clean and not tokens:
            tokens = [q_clean]
        if tokens:
            # Ranked OR-matching across query tokens (name weighted higher than summary/metadata)
            or_clauses = []
            for tok in tokens:
                like = f"%{tok}%"
                or_clauses.append("(LOWER(name) LIKE ? OR LOWER(summary) LIKE ? OR LOWER(metadata_json) LIKE ?)")
                params.extend([like, like, like])
            clauses.append("(" + " OR ".join(or_clauses) + ")")
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        with self._lock:
            fetch_lim = max(lim * 4, 100) if tokens else lim
            node_rows = self._conn.execute(
                f"SELECT * FROM kg_nodes {where} ORDER BY updated_at DESC, id DESC LIMIT ?",
                (*params, fetch_lim),
            ).fetchall()
            nodes = [self._kg_node_dict(r) for r in node_rows]
            if tokens:
                def _score(n: dict[str, Any]) -> tuple[int, str, int]:
                    nl = (n.get("name") or "").lower()
                    sl = (n.get("summary") or "").lower()
                    ml = str(n.get("metadata") or "").lower()
                    sc = 0
                    if q_clean in nl:
                        sc += 6
                    for tok in tokens:
                        if tok in nl:
                            sc += 3
                        elif tok in sl or tok in ml:
                            sc += 1
                    return (sc, str(n.get("updated_at") or ""), int(n.get("id") or 0))

                nodes.sort(key=_score, reverse=True)
                nodes = nodes[:lim]
            node_ids = [n["id"] for n in nodes]
            out_map: dict[int, list[dict[str, Any]]] = {nid: [] for nid in node_ids}
            in_map: dict[int, list[dict[str, Any]]] = {nid: [] for nid in node_ids}
            if node_ids:
                marks = ",".join("?" * len(node_ids))
                edge_rows = self._conn.execute(
                    f"SELECT e.id, e.src_id, e.relation, e.dst_id, e.detail, e.source_task_id, "
                    f"s.name AS src_name, s.kind AS src_kind, d.name AS dst_name, d.kind AS dst_kind "
                    f"FROM kg_edges e "
                    f"JOIN kg_nodes s ON s.id = e.src_id "
                    f"JOIN kg_nodes d ON d.id = e.dst_id "
                    f"WHERE e.src_id IN ({marks}) OR e.dst_id IN ({marks}) "
                    f"ORDER BY e.id DESC LIMIT 200",
                    (*node_ids, *node_ids),
                ).fetchall()
                for er in edge_rows:
                    sid, did = int(er["src_id"]), int(er["dst_id"])
                    if sid in out_map:
                        out_map[sid].append(
                            {
                                "relation": er["relation"],
                                "target": er["dst_name"],
                                "target_kind": er["dst_kind"],
                                "detail": er["detail"] or "",
                                "task_id": er["source_task_id"],
                            }
                        )
                    if did in in_map:
                        in_map[did].append(
                            {
                                "relation": er["relation"],
                                "source": er["src_name"],
                                "source_kind": er["src_kind"],
                                "detail": er["detail"] or "",
                                "task_id": er["source_task_id"],
                            }
                        )
        for n in nodes:
            n["outgoing"] = out_map.get(n["id"], [])
            n["incoming"] = in_map.get(n["id"], [])
        return {"stats": self.kg_stats(), "count": len(nodes), "nodes": nodes}

    def get_kg_graph(
        self,
        query: str = "",
        kind: str = "",
        limit: int = 140,
    ) -> dict[str, Any]:
        """Return a graph payload (`nodes`, `edges`, `stats`) sized for interactive visualization.

        Orders by node degree (most connected hubs first) and includes 1-hop neighbors when
        filtering by `query`/`kind` so filtered views still show full edge context.
        """
        lim = max(1, min(300, int(limit or 140)))
        clauses: list[str] = []
        params: list[Any] = []
        if (kind or "").strip():
            clauses.append("LOWER(n.kind) = ?")
            params.append(kind.strip().lower())
        q_clean = (query or "").strip().lower()
        if q_clean:
            for tok in [t for t in q_clean.split() if t][:6]:
                like = f"%{tok}%"
                clauses.append("(LOWER(n.name) LIKE ? OR LOWER(n.summary) LIKE ?)")
                params.extend([like, like])
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        with self._lock:
            deg_rows = self._conn.execute(
                "SELECT id, COUNT(*) AS deg FROM ("
                "  SELECT src_id AS id FROM kg_edges UNION ALL SELECT dst_id AS id FROM kg_edges"
                ") GROUP BY id"
            ).fetchall()
            deg_map = {int(r["id"]): int(r["deg"]) for r in deg_rows}

            seed_rows = self._conn.execute(
                f"SELECT n.* FROM kg_nodes n {where} ORDER BY n.updated_at DESC, n.id DESC",
                tuple(params),
            ).fetchall()
            seed_nodes = [self._kg_node_dict(r) for r in seed_rows]
            seed_nodes.sort(key=lambda x: (-deg_map.get(x["id"], 0), -x["id"]))
            seed_nodes = seed_nodes[:lim]
            node_map = {n["id"]: n for n in seed_nodes}

            # If filtered, pull 1-hop neighbors up to `lim` so edges are visible
            if (clauses) and node_map and len(node_map) < lim:
                marks = ",".join("?" * len(node_map))
                sids = list(node_map.keys())
                nb_rows = self._conn.execute(
                    f"SELECT DISTINCT CASE WHEN src_id IN ({marks}) THEN dst_id ELSE src_id END AS nid "
                    f"FROM kg_edges WHERE src_id IN ({marks}) OR dst_id IN ({marks})",
                    (*sids, *sids, *sids),
                ).fetchall()
                missing = [int(r["nid"]) for r in nb_rows if int(r["nid"]) not in node_map]
                missing.sort(key=lambda nid: -deg_map.get(nid, 0))
                missing = missing[: max(0, lim - len(node_map))]
                if missing:
                    m2 = ",".join("?" * len(missing))
                    for nr in self._conn.execute(f"SELECT * FROM kg_nodes WHERE id IN ({m2})", tuple(missing)).fetchall():
                        nd = self._kg_node_dict(nr)
                        node_map[nd["id"]] = nd

            edges: list[dict[str, Any]] = []
            if node_map:
                ids = list(node_map.keys())
                marks = ",".join("?" * len(ids))
                erows = self._conn.execute(
                    f"SELECT id, src_id, relation, dst_id, detail, source_task_id "
                    f"FROM kg_edges WHERE src_id IN ({marks}) AND dst_id IN ({marks}) "
                    f"ORDER BY id DESC LIMIT 600",
                    (*ids, *ids),
                ).fetchall()
                edges = [
                    {
                        "id": int(r["id"]),
                        "src_id": int(r["src_id"]),
                        "dst_id": int(r["dst_id"]),
                        "relation": r["relation"],
                        "detail": r["detail"] or "",
                        "source_task_id": r["source_task_id"],
                    }
                    for r in erows
                ]
        nodes_out = []
        for n in node_map.values():
            n["degree"] = deg_map.get(n["id"], 0)
            nodes_out.append(n)
        nodes_out.sort(key=lambda x: (-x["degree"], -x["id"]))
        return {"stats": self.kg_stats(), "nodes": nodes_out, "edges": edges}

    @staticmethod
    def _kg_node_dict(r: sqlite3.Row) -> dict[str, Any]:
        import json

        try:
            meta = json.loads(r["metadata_json"] or "{}")
        except Exception:  # noqa: BLE001
            meta = {}
        return {
            "id": int(r["id"]),
            "name": r["name"],
            "kind": r["kind"],
            "summary": r["summary"] or "",
            "metadata": meta,
            "source_task_id": r["source_task_id"],
            "created_at": r["created_at"] or "",
            "updated_at": r["updated_at"] or "",
        }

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