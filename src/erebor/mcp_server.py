"""MCP server exposing the swarm queue and store over Streamable HTTP.

The daemon builds an MCPServer backed by the shared SQLite store, Chroma vector store,
and Budget, then mounts its streamable-http app alongside the dashboard on one process.
"""
from __future__ import annotations

import base64
import binascii
import hmac
import json
import os
from typing import Any

from mcp.server.mcpserver import MCPServer

from .config import RESUME_CONTEXT_CHARS, AgentType, PodmanConfig
from .llm import Budget, TaggedBudget
from .logging import get_logger
from .store.db import Agent, Task, TaskStore
from .store.vectors import VectorStore

log = get_logger()

MAX_ARTEFACT_BYTES = 2 * 1024 * 1024
LEAN_TITLE_CHARS = 60
LEAN_DESC_CHARS = 120
EXEC_LOG_PREVIEW_CHARS = 4000
KG_RESOURCE_LIMIT = 100


def _task_dict(
    t: Task,
    store: TaskStore | None = None,
    lean: bool = False,
    dag_depths: dict[int, int] | None = None,
) -> dict[str, Any]:
    d = t.to_dict()
    if lean:
        # Bulk/list view: keep lightweight fields plus dependency flags, drop heavy bodies
        # so a large queue stays well under the MCP SSE event size limit.
        d["has_result"] = bool(t.result)
        d["title"] = (d["title"] or "")[:LEAN_TITLE_CHARS]
        d["description"] = (d["description"] or "")[:LEAN_DESC_CHARS]
        d["result"] = ""
        d["resume_context"] = ""
    if store is not None:
        d["dependencies"] = store.get_dependencies(t.id)
        d["ready"] = store.dependencies_satisfied(t.id)
        d["unsatisfiable"] = store.unsatisfiable(t.id)
        d["followups"] = store.get_followups(t.id)
        d["dag_depth"] = dag_depths.get(t.id, 0) if dag_depths is not None else store.task_dag_depth(t.id)
    return d


def _agent_dict(a: Agent) -> dict[str, Any]:
    return a.to_dict()


class _APIKeyMiddleware:
    """ASGI middleware enforcing Bearer / X-API-Key authentication on the Erebor MCP server."""

    def __init__(self, app: Any, api_key: str) -> None:
        self.app = app
        self._api_key = (api_key or "").strip()

    @staticmethod
    def _extract_key(headers: list[tuple[bytes, bytes]]) -> str:
        auth = ""
        x_key = ""
        for k, v in headers:
            kl = k.lower()
            if kl == b"authorization":
                auth = v.decode("latin-1").strip()
            elif kl == b"x-api-key":
                x_key = v.decode("latin-1").strip()
        if auth.lower().startswith("bearer "):
            return auth[7:].strip()
        return x_key

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if not self._api_key or scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        provided = self._extract_key(scope.get("headers") or [])
        if provided and hmac.compare_digest(provided, self._api_key):
            await self.app(scope, receive, send)
            return
        body = b'{"error":"Unauthorized: invalid or missing MCP API key"}'
        await send(
            {
                "type": "http.response.start",
                "status": 401,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode("ascii")),
                    (b"www-authenticate", b"Bearer"),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})


class EreborServer:
    def __init__(
        self,
        store: TaskStore,
        vectors: VectorStore,
        budget: Budget,
        agent_types: list[AgentType] | None = None,
        artefacts_path: str = "artefacts",
        lease_ttl_seconds: float = 240.0,
        llm: Any = None,
        kg_llm: Any = None,
        podman: PodmanConfig | None = None,
        max_requeues: int = 3,
        api_key: str = "",
        paper_max_turns: int = 30,
        paper: Any = None,
    ) -> None:
        from .config import PaperConfig

        del agent_types  # retained for signature compatibility; agent_types are stored in SQLite
        self.store = store
        self.vectors = vectors
        self.budget = budget
        self.artefacts_path = artefacts_path
        self.lease_ttl_seconds = lease_ttl_seconds
        self.llm = llm
        self.kg_llm = kg_llm if kg_llm is not None else llm
        self.podman = podman or PodmanConfig()
        self.max_requeues = int(max_requeues)
        self.api_key = (api_key or "").strip()
        self.paper_cfg = paper if isinstance(paper, PaperConfig) else PaperConfig(max_turns=max(1, int(paper_max_turns or 30)))
        self.paper_max_turns = max(1, int(self.paper_cfg.max_turns or paper_max_turns or 30))
        self.server = MCPServer("erebor", instructions="Erebor Automated Research Platform MCP interface.")
        self._register_tools()
        self._register_resources()

    def build_http_app(
        self,
        *,
        host: str = "127.0.0.1",
        streamable_http_path: str = "/mcp",
        **kwargs: Any,
    ) -> Any:
        """Build the Starlette ASGI app for Streamable HTTP, wrapped with API-key auth if configured."""
        app = self.server.streamable_http_app(
            streamable_http_path=streamable_http_path,
            host=host,
            **kwargs,
        )
        if self.api_key:
            return _APIKeyMiddleware(app, self.api_key)
        return app

    async def run_streamable_http_async(
        self,
        *,
        host: str = "127.0.0.1",
        port: int = 8000,
        streamable_http_path: str = "/mcp",
        **kwargs: Any,
    ) -> None:
        """Serve the MCP Streamable HTTP endpoint (enforcing API-key auth when `self.api_key` is set)."""
        import uvicorn

        app = self.build_http_app(host=host, streamable_http_path=streamable_http_path, **kwargs)
        log_level = str(getattr(getattr(self.server, "settings", None), "log_level", "info")).lower()
        config = uvicorn.Config(app, host=host, port=port, log_level=log_level)
        server = uvicorn.Server(config)
        await server.serve()

    # ---------------------------------------------------------- helpers
    def _task_json(self, states: list[str] | None = None, limit: int | None = None, lean: bool = False) -> str:
        tasks = self.store.get_tasks(states)
        if limit:
            tasks = tasks[:limit]
        dag_depths = self.store.get_dag_depths()
        return json.dumps([_task_dict(t, self.store, lean=lean, dag_depths=dag_depths) for t in tasks])

    def _clear_task_indexes(self, task_id: int) -> None:
        cid = self.store.forget_embedding(task_id)
        if cid and self.vectors is not None:
            self.vectors.delete(cid, task_id=task_id)
        self.store.delete_kg_for_task(task_id)

    def _collect_parent_context(
        self, task_id: int
    ) -> tuple[list[dict[str, Any]], dict[str, str], dict[str, list[str]]]:
        parent_results: list[dict[str, Any]] = []
        parent_workdirs: dict[str, str] = {}
        parent_artefacts: dict[str, list[str]] = {}
        for pid in self.store.get_dependencies(task_id):
            pt = self.store.get_task(pid)
            pdir = os.path.join(self.artefacts_path, f"task-{pid}")
            if os.path.isdir(pdir):
                parent_workdirs[str(pid)] = os.path.abspath(pdir)
            p_arts = sorted({a["name"] for a in self.store.get_artefacts(pid) if a.get("name")})
            if p_arts:
                parent_artefacts[str(pid)] = p_arts
            if pt and (pt.result or "").strip():
                parent_results.append(
                    {
                        "id": pt.id,
                        "title": pt.title,
                        "result": (pt.result or "")[:RESUME_CONTEXT_CHARS],
                    }
                )
        return parent_results, parent_workdirs, parent_artefacts

    def _daemon_llm(self, category: str) -> Any:
        base = self.kg_llm if (category or "").strip().lower() == "kg" else self.llm
        if base is None:
            return None
        if hasattr(base, "with_budget") and self.budget is not None:
            tagged = TaggedBudget(
                self.budget,
                lambda inp, out, cost, model: self.store.record_daemon_usage(category, model, inp, out, cost),
            )
            return base.with_budget(tagged)
        return base

    def _index_verified_task(self, task_id: int, task: Task) -> None:
        if self.vectors is not None:
            try:
                cid = f"task-{task_id}"
                meta = {
                    "task_id": task_id,
                    "title": (task.title or "")[:120],
                    "agent_type": task.required_agent_type or "research",
                }
                self.vectors.upsert(cid, f"{task.title}\n{task.description}\n===RESULT===\n{task.result or ''}", meta)
                self.store.register_embedding(task_id, cid)
            except Exception as exc:  # noqa: BLE001 - embedding must never block verification
                log.warning("verify_task: embedding failed for task %s (%s); task still verified", task_id, type(exc).__name__)
        try:
            from .store.kg import extract_kg_from_task

            existing_nodes = self.store.kg_canonical_nodes(limit=50)
            payload = extract_kg_from_task(
                task.title or "",
                task.description or "",
                task.result or "",
                llm=self._daemon_llm("kg"),
                existing_nodes=existing_nodes,
            )
            if payload.get("nodes") or payload.get("edges"):
                counts = self.store.ingest_kg_payload(task_id, payload)
                log.info(
                    "verify_task: kg indexed task %s (%d node(s), %d edge(s))",
                    task_id,
                    counts["nodes"],
                    counts["edges"],
                )
        except Exception as exc:  # noqa: BLE001 - KG indexing must never block verification
            log.warning("verify_task: kg indexing failed for task %s (%s); task still verified", task_id, type(exc).__name__)

    def _read_execution_log(self, detail: dict[str, Any]) -> str:
        for a in reversed(detail.get("artefacts") or []):
            if a.get("name") in ("last_execute.log", "exec_stdout.txt") and a.get("relpath"):
                fpath = os.path.join(self.artefacts_path, a["relpath"])
                if os.path.isfile(fpath):
                    try:
                        with open(fpath, encoding="utf-8", errors="replace") as fh:
                            return fh.read(EXEC_LOG_PREVIEW_CHARS)
                    except OSError as exc:
                        log.debug("get_task_detail: failed reading %s: %s", fpath, exc)
                    break
        return ""

    # ---------------------------------------------------------- tools
    def _register_tools(self) -> None:
        self._register_worker_tools(self.server)
        self._register_orchestrator_tools(self.server)
        self._register_run_tools(self.server)

    def _register_worker_tools(self, s: MCPServer) -> None:
        @s.tool(name="claim_task", description="Claim the highest-priority task: a queued task, or a running task whose agent's lease lapsed (crash recovery). Optionally filter by allowed_types and allowed_difficulties.")
        def claim_task(
            agent_id: str | None = None,
            allowed_types: list[str] | None = None,
            allowed_difficulties: list[str] | None = None,
        ) -> str:
            got = self.store.claim_next(
                agent_id or "agent",
                self.lease_ttl_seconds,
                allowed_types=allowed_types,
                allowed_difficulties=allowed_difficulties,
            )
            if not got:
                return json.dumps({"claimed": False})
            task, prior_state = got
            workdir = os.path.join(self.artefacts_path, f"task-{task.id}")
            os.makedirs(workdir, exist_ok=True)
            detail = self.store.task_detail(task.id)
            parent_results, parent_workdirs, parent_artefacts = self._collect_parent_context(task.id)
            return json.dumps(
                {
                    "claimed": True,
                    "recovered": prior_state == "running",
                    "workdir": workdir,
                    "parent_workdirs": parent_workdirs,
                    "parent_artefacts": parent_artefacts,
                    "lease_ttl": self.lease_ttl_seconds,
                    "task": _task_dict(task, self.store),
                    "prior_activity": detail["activity"] if detail else [],
                    "prior_transcript": [t["delta"] for t in (detail["transcript"] if detail else [])],
                    "prior_artefacts": sorted({a["name"] for a in (detail["artefacts"] if detail else []) if a.get("name")}),
                    "resume_context": task.resume_context or "",
                    "parent_results": parent_results,
                    "agent_types": self.store.get_agent_types(),
                    "tools": self.store.get_tool_configs(),
                    "agent_llm_by_difficulty": self.store.get_agent_llm_configs(),
                }
            )

        @s.tool(name="submit_result", description="Submit an agent's result for a running task; marks it completed.")
        def submit_result(task_id: int, result: str) -> str:
            try:
                t = self.store.submit_result(task_id, result, actor="agent")
            except ValueError:
                cur = self.store.get_task(task_id)
                state = cur.state if cur else "?"
                log.warning("submit_result: task %s not running (state=%s); rejecting", task_id, state)
                return json.dumps({"ok": False, "error": f"task not running (state={state})"})
            if not t:
                return json.dumps({"ok": False, "error": "no such task"})
            return json.dumps({"ok": True, "task_id": task_id})

        @s.tool(name="renew_lease", description="Renew an agent's lease on a task it is still working on.")
        def renew_lease(task_id: int, agent_id: str) -> str:
            ok = self.store.renew_lease(task_id, agent_id, self.lease_ttl_seconds)
            return json.dumps({"ok": ok})

        @s.tool(name="release_task", description="Return a running task to the queue, clear its lease, and preserve unfinished work as a partial_result.md artefact (agent closed/crashed with unsubmitted work).")
        def release_task(task_id: int, actor: str = "agent", partial_result: str | None = None) -> str:
            detail = self.store.task_detail(task_id)
            content = partial_result if partial_result is not None else ""
            if not content:
                content = "".join(t["delta"] for t in (detail["transcript"] if detail else [])).strip()
            if content:
                self.store.save_artefact(task_id, "partial_result.md", content, "markdown", base_dir=self.artefacts_path)
            self.store.release_task(task_id, actor=actor)
            return json.dumps({"ok": True})

        @s.tool(name="mark_failed", description="Mark a running task as failed.")
        def mark_failed(task_id: int, detail: str = "") -> str:
            try:
                self.store.transition(task_id, "failed", actor="agent", detail=detail)
            except ValueError:
                log.warning("mark_failed: task %s not in a failable state (state already moved)", task_id)
            return json.dumps({"ok": True})

        @s.tool(name="report_activity", description="Append a stage/progress line to a task's activity timeline.")
        def report_activity(task_id: int, stage: str, message: str = "", detail: str = "") -> str:
            row = self.store.add_activity(task_id, stage, message, detail)
            return json.dumps({"ok": True, "id": row["id"]})

        @s.tool(name="report_transcript", description="Append a raw LLM transcript segment for a task.")
        def report_transcript(task_id: int, delta: str) -> str:
            self.store.append_transcript(task_id, delta)
            return json.dumps({"ok": True})

        @s.tool(name="save_artefact", description="Persist a text or base64-encoded binary artefact produced for a task on the daemon.")
        def save_artefact(task_id: int, name: str, content: str, kind: str = "text", encoding: str = "utf-8") -> str:
            payload: str | bytes = content
            if (encoding or "").strip().lower() == "base64":
                try:
                    payload = base64.b64decode(content.encode("ascii"))
                except (binascii.Error, ValueError) as exc:
                    return json.dumps({"ok": False, "error": f"invalid base64 payload: {exc}"})
            a = self.store.save_artefact(task_id, name, payload, kind, base_dir=self.artefacts_path)
            return json.dumps({"ok": True, "artefact": a})

        @s.tool(name="get_artefact", description="Fetch a task artefact over MCP (zero-shared-disk sync for remote workers).")
        def get_artefact(task_id: int, name: str) -> str:
            if not (name or "").strip():
                return json.dumps({"ok": False, "error": "invalid artefact name"})
            safe_name = TaskStore._safe_artefact_name(name)
            fpath = os.path.join(self.artefacts_path, f"task-{int(task_id)}", *safe_name.split("/"))
            if not os.path.isfile(fpath):
                return json.dumps({"ok": False, "error": "artefact not found"})
            size = os.path.getsize(fpath)
            if size > MAX_ARTEFACT_BYTES:
                return json.dumps({"ok": False, "error": f"artefact too large ({size} bytes > 2MB limit)"})
            with open(fpath, "rb") as f:
                raw = f.read()
            try:
                text = raw.decode("utf-8")
                return json.dumps({"ok": True, "name": safe_name, "encoding": "utf-8", "content": text})
            except UnicodeDecodeError:
                b64 = base64.b64encode(raw).decode("ascii")
                return json.dumps({"ok": True, "name": safe_name, "encoding": "base64", "content": b64})

        @s.tool(name="report_usage", description="Report token/cost usage to the global budget from outside the daemon.")
        def report_usage(input_tokens: int, output_tokens: int, cost: float | None = None, model: str = "", task_id: int | None = None) -> str:
            if (cost is None or cost == 0.0) and (input_tokens > 0 or output_tokens > 0) and model in self.budget.pricing:
                cost = None
            resolved_cost = self.budget.record(input_tokens, output_tokens, cost, model)
            if task_id is not None:
                self.store.record_task_usage(int(task_id), model, input_tokens, output_tokens, resolved_cost)
            exhausted = self.budget.exhausted()
            if exhausted:
                rs = self.store.get_run()
                if rs.status == "running":
                    rs.status = exhausted
                    self.store.set_run(rs)
            return json.dumps({"total_tokens": self.budget.total_tokens, "cost": self.budget.cost})

        @s.tool(name="search_context", description="Semantic search over verified task context (optionally filtered by agent_type).")
        def search_context(query: str, k: int = 5, agent_type: str = "") -> str:
            if self.vectors is None:
                return json.dumps([])
            return json.dumps(self.vectors.search(query, k=k, agent_type=agent_type or None))

        @s.tool(name="query_graph", description="Query the verified Research Knowledge Graph for canonical symbols, theorems, assumptions, algorithms, experiments, citations, and their 1-hop or 2-hop typed relations.")
        def query_graph(
            query: str = "",
            kind: str = "",
            limit: int = 15,
            src_kind: str = "",
            relation: str = "",
            dst_kind: str = "",
            hops: int = 1,
        ) -> str:
            return json.dumps(
                self.store.query_kg(
                    query=query,
                    kind=kind,
                    limit=limit,
                    src_kind=src_kind,
                    relation=relation,
                    dst_kind=dst_kind,
                    hops=hops,
                )
            )

        @s.tool(name="get_kg_bridges", description="Return deterministic 2-hop cross-task KG bridges (shared symbols/assumptions, contradiction propagation chains, and theory-vs-empirical coverage).")
        def get_kg_bridges(limit: int = 12) -> str:
            return json.dumps(self.store.kg_cross_task_bridges(limit=limit))

        @s.tool(name="register_agent", description="Register an agent harness with the daemon. Agent identity is anchored by workdir/agent_uid, so reconnecting from the same run directory reuses the same agent id.")
        def register_agent(name: str, agent_type: str, workdir: str = "", hostname: str = "", agent_uid: str = "", pid: int | None = None) -> str:
            a = self.store.register_agent(name, agent_type, pid=pid, workdir=workdir, hostname=hostname, uid=agent_uid)
            return json.dumps(
                {
                    "ok": True,
                    "agent": _agent_dict(a),
                    "podman": {
                        "images": dict(self.podman.images or {}),
                        "run_flags": list(self.podman.run_flags or []),
                        "timeout": int(getattr(self.podman, "timeout", 120) or 120),
                        "timeouts": dict(getattr(self.podman, "timeouts", {}) or {}),
                    },
                    "max_requeues": self.max_requeues,
                    "budget": {
                        "max_tokens": int(self.budget.caps.max_tokens or 0),
                        "max_money": float(self.budget.caps.max_money or 0.0),
                    },
                    "pricing": {
                        m: {"input": float(ip), "output": float(op)}
                        for m, (ip, op) in (self.budget.pricing or {}).items()
                    },
                    "agent_types": self.store.get_agent_types(),
                    "tools": self.store.get_tool_configs(),
                    "agent_llm_by_difficulty": self.store.get_agent_llm_configs(),
                }
            )

    def _register_orchestrator_tools(self, s: MCPServer) -> None:
        @s.tool(name="add_verdict", description="Record why a task was reviewed (verified, requeued, incomplete, or failed) on its verdict history.")
        def add_verdict(task_id: int, decision: str, note: str = "") -> str:
            row = self.store.add_verdict(task_id, decision, note)
            return json.dumps({"ok": True, "verdict_id": row["id"]})

        @s.tool(name="propose_task", description="Place a new task into the queue as 'proposed' for approval.")
        def propose_task(title: str, description: str, required_agent_type: str = "", priority: int = 0, created_by: str = "", difficulty: str = "medium") -> str:
            t = self.store.add_task(
                title, description, required_agent_type or None, priority, "proposed", created_by or "dashboard", difficulty=difficulty
            )
            return json.dumps({"ok": True, "task": _task_dict(t)})

        @s.tool(name="set_priority", description="Change a task's priority.")
        def set_priority(task_id: int, priority: int) -> str:
            self.store.set_priority(task_id, priority)
            return json.dumps({"ok": True})

        @s.tool(name="edit_task_description", description="Edit a task's description.")
        def edit_task_description(task_id: int, description: str) -> str:
            self.store.set_description(task_id, description)
            return json.dumps({"ok": True})

        @s.tool(name="approve_task", description="Orchestrator: approve a proposed task into queued.")
        def approve_task(task_id: int) -> str:
            self.store.transition(task_id, "queued", actor="orchestrator")
            return json.dumps({"ok": True})

        @s.tool(name="reject_task", description="Orchestrator: remove a proposed task entirely.")
        def reject_task(task_id: int) -> str:
            self.store.delete_task(task_id)
            return json.dumps({"ok": True})

        @s.tool(name="verify_task", description="Orchestrator: confirm a completed task is verified and index its result in the vector store and knowledge graph.")
        def verify_task(task_id: int) -> str:
            t = self.store.transition(task_id, "verified", actor="orchestrator")
            if t:
                self._index_verified_task(task_id, t)
            return json.dumps({"ok": True})

        @s.tool(name="fail_task", description="Orchestrator: move a completed task to the terminal `failed` state (it was superseded by replacement sub-tasks or given up after max requeues).")
        def fail_task(task_id: int) -> str:
            cur = self.store.get_task(task_id)
            if not cur:
                return json.dumps({"ok": False, "error": "no such task"})
            self._clear_task_indexes(task_id)
            if cur.state == "failed":
                return json.dumps({"ok": True, "state": "failed"})
            try:
                t = self.store.transition(task_id, "failed", actor="orchestrator", detail="superseded / gave up")
            except ValueError as exc:
                log.warning("fail_task: task %s not failable (state=%s): %s", task_id, cur.state, exc)
                return json.dumps({"ok": False, "error": str(exc)})
            return json.dumps({"ok": True, "state": t.state if t else None})

        @s.tool(name="requeue_task", description="Orchestrator: requeue a completed/failed task (optionally clearing its result, seeding resume_context from partial output, or updating difficulty).")
        def requeue_task(task_id: int, clear_result: bool = True, new_description: str = "", seed_resume: bool = False, difficulty: str = "") -> str:
            cur = self.store.get_task(task_id)
            if seed_resume and cur and cur.result:
                self.store.set_resume_context(task_id, cur.result[-RESUME_CONTEXT_CHARS:])
            elif clear_result:
                self.store.set_resume_context(task_id, "")
            if new_description:
                self.store.set_description(task_id, new_description)
            if difficulty:
                self.store.set_difficulty(task_id, difficulty)
            if clear_result:
                self.store.set_result(task_id, "")
            self._clear_task_indexes(task_id)
            self.store.transition(task_id, "queued", actor="orchestrator", detail="requeued")
            self.store.incr_requeue_count(task_id)
            return json.dumps({"ok": True})

        @s.tool(name="requeue_running_tasks", description="Orchestrator: on startup, reclaim expired running leases back to queued (or force-reset all running tasks when force=True).")
        def requeue_running_tasks(force: bool = False) -> str:
            ids = self.store.reset_stuck_running() if force else self.store.reset_expired_running()
            return json.dumps({"ok": True, "count": len(ids)})

        @s.tool(name="create_task", description="Orchestrator: create a task directly in queued state.")
        def create_task(title: str, description: str, required_agent_type: str = "", priority: int = 0, followup_of: int | None = None, difficulty: str = "medium") -> str:
            t = self.store.add_task(title, description, required_agent_type or None, priority, "queued", "orchestrator", followup_of=followup_of, difficulty=difficulty)
            return json.dumps({"ok": True, "task": _task_dict(t)})

        @s.tool(name="get_dependents", description="Orchestrator: ids of tasks that depend on this task (its children).")
        def get_dependents(task_id: int) -> str:
            return json.dumps(self.store.get_dependents(task_id))

        @s.tool(name="add_dependencies", description="Orchestrator: record that a task depends on other tasks (its parents).")
        def add_dependencies(task_id: int, parent_ids: list[int]) -> str:
            self.store.add_dependencies(task_id, parent_ids)
            return json.dumps({"ok": True})

        @s.tool(name="replace_dependencies", description="Orchestrator: swap a task's parent dependencies (drop old parents, add new ones). Used when a failed task is replaced by rewrite sub-tasks.")
        def replace_dependencies(task_id: int, old_parent_ids: list[int], new_parent_ids: list[int]) -> str:
            self.store.replace_dependency_parent(task_id, old_parent_ids, new_parent_ids)
            return json.dumps({"ok": True})

        @s.tool(name="set_children_generated", description="Orchestrator: mark a task as already expanded into sub-tasks (idempotent).")
        def set_children_generated(task_id: int) -> str:
            self.store.mark_children_generated(task_id)
            return json.dumps({"ok": True})

        @s.tool(name="set_agent_types", description="Orchestrator: publish [[agent_types]] definitions to the daemon so worker agents inherit them automatically.")
        def set_agent_types(agent_types: list[dict[str, Any]]) -> str:
            self.store.set_agent_types(agent_types)
            return json.dumps({"ok": True, "count": len(agent_types)})

        @s.tool(name="set_tool_configs", description="Orchestrator: publish [tools.*] definitions (builtin, http, mcp) to the daemon so worker agents inherit them automatically.")
        def set_tool_configs(tools: dict[str, dict[str, Any]]) -> str:
            self.store.set_tool_configs(tools)
            return json.dumps({"ok": True, "count": len(tools)})

        @s.tool(name="set_agent_llm_configs", description="Orchestrator: publish [llm.easy|medium|hard] worker model overrides to the daemon so worker agents inherit them automatically.")
        def set_agent_llm_configs(configs: dict[str, dict[str, Any]]) -> str:
            self.store.set_agent_llm_configs(configs)
            return json.dumps({"ok": True, "count": len(configs or {})})

        @s.tool(name="orchestrator_heartbeat", description="Orchestrator: report liveness and the action it is currently performing.")
        def orchestrator_heartbeat(uid: str, status: str, message: str, detail: str = "") -> str:
            self.store.orchestrator_heartbeat(uid, status, message, detail)
            return json.dumps({"ok": True})

    def _register_run_tools(self, s: MCPServer) -> None:
        @s.tool(name="start_run", description="Set the research question and start the run.")
        def start_run(question: str) -> str:
            _, rs = self.store.start_run(question)
            return json.dumps({"ok": True, "status": rs.status})

        @s.tool(name="pause_run", description="Soft-pause the current run (blocks new task claims while active tasks finish).")
        def pause_run(reason: str = "", auto: bool = False) -> str:
            paused, rs = self.store.pause_run(auto=bool(auto), reason=reason)
            if paused and reason:
                self.store.audit.record("agent", None, "running", "paused", detail=reason[:300])
            return json.dumps({"ok": True, "paused": paused, "auto_paused": rs.auto_paused, "status": rs.status})

        @s.tool(name="resume_run", description="Resume a paused run (when auto_only=True, only resumes runs auto-paused by LLM errors).")
        def resume_run(reason: str = "", auto_only: bool = False) -> str:
            resumed, rs = self.store.resume_or_start_run(auto_only=bool(auto_only))
            if resumed and reason:
                self.store.audit.record("agent", None, "paused", "running", detail=reason[:300])
            return json.dumps({"ok": True, "resumed": resumed, "status": rs.status})

        @s.tool(name="set_run_steering", description="Orchestrator: set awaiting_steering flag and optionally consume human-requested expansion quota.")
        def set_run_steering(awaiting_steering: bool = False, consume_expand: int = 0) -> str:
            rs = self.store.set_steering(awaiting=awaiting_steering, consume_expand=consume_expand)
            return json.dumps({"ok": True, "awaiting_steering": rs.awaiting_steering, "expand_request": rs.expand_request})

        @s.tool(name="get_pending_orchestrator_messages", description="Orchestrator: list pending human Q&A or direction-spawn messages.")
        def get_pending_orchestrator_messages(limit: int = 10) -> str:
            return json.dumps(self.store.get_orchestrator_messages(status="pending", limit=limit))

        @s.tool(name="reply_orchestrator_message", description="Orchestrator: record reply and optional created task IDs for a human message.")
        def reply_orchestrator_message(
            message_id: int,
            response: str,
            status: str = "answered",
            tasks_created: list[int] | None = None,
        ) -> str:
            msg = self.store.answer_orchestrator_message(
                message_id,
                response,
                status=status,
                tasks_created=tasks_created,
            )
            return json.dumps({"ok": msg is not None, "message": msg})

        @s.tool(name="end_erebor", description="End Erebor run.")
        def end_erebor(reason: str = "ended") -> str:
            rs = self.store.get_run()
            rs.status = "budget_exhausted" if reason == "budget_exhausted" else "ended"
            self.store.set_run(rs)
            return json.dumps({"ok": True})

        @s.tool(name="publish_report", description="Orchestrator: publish the final report and mark run answered.")
        def publish_report(markdown: str) -> str:
            rs = self.store.get_run()
            rs.final_report = markdown
            rs.status = "answered"
            self.store.set_run(rs)
            return json.dumps({"ok": True, "status": rs.status})

        @s.tool(name="finalize_report", description="Build the final report from all verified tasks and mark the run answered (no LLM; a manual override).")
        def finalize_report() -> str:
            rs, count = self.store.finalize_report()
            return json.dumps({"ok": True, "status": rs.status, "tasks_verified": count})

        @s.tool(name="create_paper", description="Compile verified tasks on the fly into a publication-grade academic research paper.")
        def create_paper(max_turns: int | None = None) -> str:
            from .paper import generate_research_paper, write_paper_markdown

            rs = self.store.get_run()
            verified_tasks = self.store.get_tasks(["verified"])
            report_text = (
                self.store.format_report(verified_tasks, question=rs.question)
                if verified_tasks
                else (rs.final_report or "")
            )
            if not report_text.strip():
                return json.dumps({"ok": False, "error": "No verified tasks available to generate a paper"})
            eff_turns = max(1, int(max_turns)) if max_turns is not None else self.paper_max_turns
            paper_stats: dict[str, Any] = {}
            paper_text = generate_research_paper(
                report_text,
                question=rs.question,
                llm=self._daemon_llm("paper"),
                store=self.store,
                vectors=self.vectors,
                artefacts_path=self.artefacts_path,
                max_turns=eff_turns,
                kg_hops=self.paper_cfg.kg_hops,
                thread_num=self.paper_cfg.thread_num,
                temperature=self.paper_cfg.temperature,
                outline_passes=self.paper_cfg.outline_passes,
                max_output_tokens=self.paper_cfg.max_output_tokens,
                stats_out=paper_stats,
            )
            self.store.save_paper(
                paper_text,
                turns_used=int(paper_stats.get("turns_used") or 0),
                max_turns=int(paper_stats.get("max_turns") or eff_turns),
            )
            saved_path = write_paper_markdown(self.artefacts_path, paper_text)
            return json.dumps(
                {
                    "ok": True,
                    "paper_length": len(paper_text),
                    "paper_path": str(saved_path) if saved_path else None,
                }
            )

        @s.tool(name="get_task_detail", description="Full detail for a task: state, result, activity timeline, transcript, artefacts.")
        def get_task_detail(task_id: int) -> str:
            detail = self.store.task_detail(task_id)
            if not detail:
                return json.dumps({"ok": False, "error": "no such task", "id": task_id})
            exec_log = self._read_execution_log(detail)
            if exec_log:
                detail["execution_log"] = exec_log
            return json.dumps(detail)

    # ---------------------------------------------------------- resources
    def _register_resources(self) -> None:
        s = self.server

        @s.resource("erebor://tasks", name="tasks", description="All tasks in the queue.", mime_type="application/json")
        def tasks() -> str:
            return self._task_json(lean=True)

        @s.resource("erebor://agents", name="agents", description="Registered agent harnesses.", mime_type="application/json")
        def agents() -> str:
            return json.dumps([_agent_dict(a) for a in self.store.get_agents()])

        @s.resource("erebor://orchestrator", name="orchestrator", description="Orchestrator liveness status and recent activity.", mime_type="application/json")
        def orchestrator() -> str:
            return json.dumps({
                "agent": self.store.get_orchestrator(),
                "activity": self.store.get_orchestrator_activity(),
            })

        @s.resource("erebor://run", name="run", description="Run status, question, and report link.", mime_type="application/json")
        def run() -> str:
            rs = self.store.get_run()
            return json.dumps(
                {
                    "status": rs.status,
                    "question": rs.question,
                    "started_at": rs.started_at,
                    "report_link": "/report" if rs.final_report else None,
                    "has_report": bool(rs.final_report),
                    "paper_link": "/paper" if rs.final_paper else None,
                    "has_paper": bool(rs.final_paper),
                    "awaiting_steering": bool(rs.awaiting_steering),
                    "expand_request": int(rs.expand_request or 0),
                    "steering_direction": rs.steering_direction or "",
                    "auto_paused": bool(rs.auto_paused),
                    "pause_reason": rs.pause_reason or "",
                }
            )

        @s.resource("erebor://paper", name="paper", description="The generated research paper.", mime_type="text/markdown")
        def paper() -> str:
            rs = self.store.get_run()
            return rs.final_paper or ""

        @s.resource("erebor://kg", name="kg", description="Verified Research Knowledge Graph nodes, relations, and stats.", mime_type="application/json")
        def kg() -> str:
            return json.dumps(self.store.query_kg(limit=KG_RESOURCE_LIMIT))

        @s.resource("erebor://usage", name="usage", description="Token and cost counters (total, per-model, and daemon category breakdowns).")
        def usage() -> str:
            return json.dumps({**self.budget.to_dict(), "by_daemon": self.store.get_daemon_usage()})
