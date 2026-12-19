"""SQLite DDL schema and idempotent column migrations for TaskStore."""
from __future__ import annotations

import sqlite3

SCHEMA_SQL = """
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
CREATE TABLE IF NOT EXISTS daemon_usage (
    category TEXT NOT NULL,
    model TEXT NOT NULL DEFAULT '',
    tokens_in INTEGER DEFAULT 0,
    tokens_out INTEGER DEFAULT 0,
    cost REAL DEFAULT 0,
    calls INTEGER DEFAULT 0,
    PRIMARY KEY (category, model)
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
CREATE TABLE IF NOT EXISTS orchestrator_messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    kind TEXT NOT NULL DEFAULT 'question',
    prompt TEXT NOT NULL,
    response TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'pending',
    tasks_created TEXT NOT NULL DEFAULT '[]',
    requested_count INTEGER NOT NULL DEFAULT 0,
    answered_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_orch_msg_status ON orchestrator_messages(status);
CREATE TABLE IF NOT EXISTS paper_versions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    version INTEGER NOT NULL,
    title TEXT NOT NULL DEFAULT '',
    content TEXT NOT NULL,
    verified_tasks INTEGER NOT NULL DEFAULT 0,
    turns_used INTEGER NOT NULL DEFAULT 0,
    max_turns INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);
"""

_PAPER_VERSIONS_MIGRATION_COLUMNS: tuple[tuple[str, str], ...] = (
    ("turns_used", "INTEGER NOT NULL DEFAULT 0"),
    ("max_turns", "INTEGER NOT NULL DEFAULT 0"),
)

_TASK_MIGRATION_COLUMNS: tuple[tuple[str, str], ...] = (
    ("lease_until", "TEXT"),
    ("lease_owner", "TEXT"),
    ("followup_of", "INTEGER"),
    ("followup_depth", "INTEGER DEFAULT 0"),
    ("final_retry", "INTEGER DEFAULT 0"),
    ("requeue_count", "INTEGER DEFAULT 0"),
    ("resume_context", "TEXT"),
    ("children_generated", "INTEGER DEFAULT 0"),
    ("difficulty", "TEXT NOT NULL DEFAULT 'medium'"),
)

_AGENT_MIGRATION_COLUMNS: tuple[tuple[str, str], ...] = (
    ("uid", "TEXT"),
    ("workdir", "TEXT"),
    ("hostname", "TEXT"),
    ("last_seen", "TEXT"),
    ("status_message", "TEXT"),
)

_ORCH_MSG_MIGRATION_COLUMNS: tuple[tuple[str, str], ...] = (
    ("requested_count", "INTEGER NOT NULL DEFAULT 0"),
)


def _ensure_columns(conn: sqlite3.Connection, table: str, specs: tuple[tuple[str, str], ...]) -> set[str]:
    existing = {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}
    for col_name, col_type in specs:
        if col_name not in existing:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {col_name} {col_type}")
    return existing


def apply_schema_and_migrations(conn: sqlite3.Connection) -> None:
    """Create tables/indexes and run idempotent migrations for pre-existing databases."""
    conn.executescript(SCHEMA_SQL)
    conn.commit()

    _ensure_columns(conn, "tasks", _TASK_MIGRATION_COLUMNS)
    # Backfill requeue count for legacy databases from accumulated "requeued" verdicts.
    conn.execute(
        "UPDATE tasks SET requeue_count = "
        "(SELECT COUNT(*) FROM task_verdicts v WHERE v.task_id = tasks.id AND v.decision='requeued') "
        "WHERE requeue_count == 0"
    )
    # Backfill follow-up depth from legacy "[incomplete] " title prefixes.
    conn.execute(
        "UPDATE tasks SET followup_depth = "
        "((LENGTH(title) - LENGTH(REPLACE(title, '[incomplete] ', ''))) / LENGTH('[incomplete] ')) "
        "WHERE followup_depth == 0 AND title LIKE '[incomplete] %'"
    )
    # Migrate any legacy `incomplete` tasks back to `queued`.
    conn.execute(
        "UPDATE tasks SET state='queued', lease_until=NULL, lease_owner=NULL WHERE state='incomplete'"
    )

    existing_agent_cols = _ensure_columns(conn, "agents", _AGENT_MIGRATION_COLUMNS)
    if "workdir" not in existing_agent_cols or "uid" not in existing_agent_cols:
        conn.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_agents_uid ON agents(uid)")
    _ensure_columns(conn, "orchestrator_messages", _ORCH_MSG_MIGRATION_COLUMNS)
    _ensure_columns(conn, "paper_versions", _PAPER_VERSIONS_MIGRATION_COLUMNS)
    conn.commit()
