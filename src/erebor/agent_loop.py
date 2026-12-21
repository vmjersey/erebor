"""The agent harness: an MCP client process that works one task at a time.

Loop: claim a queued task -> search prior context -> pick an agent type -> run the task
(executing produced code inside a Podman container) -> submit the result -> repeat.
"""
from __future__ import annotations

import asyncio
import inspect
import json
import os
import queue
import re
import signal
import socket
import threading
import time
from pathlib import Path
from typing import Any

from .agent_workspace import ToolDedupGuard, WorkspaceStager
from .agents import spec_for
from .client import (
    EreborClient,
    UsageReporter,
    _loads,
    call_tool_sync,
    load_or_create_uid,
    normalize_workdir,
    persist_uid,
)
from .config import RESUME_CONTEXT_CHARS, AgentConfig, AgentType, PodmanConfig, normalize_difficulty
from .llm import Budget, LLMClient, LLMConnectionError
from .logging import console, get_logger
from .podman_runner import PodmanError, PodmanRunner
from .prompts import (
    AGENT_COMPLETION_GATE_NO_EXEC_NOTE,
    AGENT_COMPLETION_GATE_PROMPT,
    AGENT_CONTINUE_PROMPT,
    AGENT_EXEC_AFTER_WRITE_NUDGE,
    AGENT_EXEC_RECONCILE_NUDGE,
    AGENT_EXEC_REQUIRED_NUDGE,
    AGENT_FINALIZE_PROMPT,
    AGENT_FINALIZE_RECOVERY_PROMPT,
    AGENT_INLINE_CODE_FOLLOWUP_TEMPLATE,
    AGENT_LENGTH_RETRY_PROMPT,
    AGENT_SYSTEM,
    AGENT_TASK_USER_TEMPLATE,
    AGENT_TOOL_BUDGET_WARNING_TEMPLATE,
)

log = get_logger()

_MAX_ADAPTIVE_OUTPUT_TOKENS = 32_768


def _step_down_reasoning(current: str | None) -> str:
    """Reduce reasoning_effort one notch to prevent token exhaustion inside reasoning."""
    cur = (current or "").strip().lower()
    if cur == "high":
        return "medium"
    return "low"


def _bump_max_tokens(current: int | None, ceiling: int = _MAX_ADAPTIVE_OUTPUT_TOKENS) -> int:
    """Double max_output_tokens up to `ceiling` when a response truncates at finish=length."""
    base = int(current or 0) or 8192
    if base >= ceiling:
        return base
    return min(ceiling, base * 2)


def _format_search_hits_json(hits: Any, max_chars: int = 8000) -> str:
    """Serialize search_context hits into bounded, always-valid JSON without breaking objects mid-string."""
    if not isinstance(hits, list):
        return json.dumps(hits, default=str)[:max_chars]
    packed: list[Any] = []
    for item in hits:
        cand = packed + [item]
        if len(json.dumps(cand, default=str)) <= max_chars:
            packed.append(item)
            continue
        if isinstance(item, dict) and item.get("text"):
            overhead = len(json.dumps(packed + [{**item, "text": ""}], default=str))
            room = max_chars - overhead - 20
            if room >= 200:
                clipped = {**item, "text": str(item["text"])[:room] + "...[truncated]"}
                if len(json.dumps(packed + [clipped], default=str)) <= max_chars:
                    packed.append(clipped)
        break
    return json.dumps(packed, default=str)


_EXEC_FAIL_RE = re.compile(
    r"(?:AssertionError|Traceback \(most recent call last\)|:\s*False\b|\bALL\s+PASS\b.*False|\bFAIL(?:ED)?\b|✗)",
    re.IGNORECASE,
)

_LAUNCHER_PATTERNS = (
    re.compile(r"""exec\(\s*open\(\s*(['"])(?P<path>[^'"\n]+\.py)\1[^)]*\)\.read\(\)"""),
    re.compile(r"""exec\(\s*(?:pathlib\.)?Path\(\s*(['"])(?P<path>[^'"\n]+\.py)\1\s*\)\.read_text\([^)]*\)"""),
    re.compile(r"""exec\(\s*compile\(\s*open\(\s*(['"])(?P<path>[^'"\n]+\.py)\1[^)]*\)\.read\(\)"""),
    re.compile(r"""with\s+open\(\s*(['"])(?P<path>[^'"\n]+\.py)\1[^)]*\)\s+as\s+\w+\s*:\s*exec\("""),
    re.compile(r"""runpy\.run_path\(\s*(['"])(?P<path>[^'"\n]+\.py)\1"""),
    re.compile(r"""subprocess\.\w+\(\s*\[\s*(['"])python3?(?:\.\d+)?\1\s*,\s*(['"])(?P<path>[^'"\n]+\.py)\2"""),
    re.compile(r"""os\.system\(\s*(['"])(?:[^'"\n]*?\s+)?python3?(?:\.\d+)?\s+(?P<path>[^\s'"\n]+\.py)"""),
)


def _resolve_executed_script(code_src: str, workdir: str | None) -> tuple[str, str] | None:
    """If code_src is a thin wrapper launching a local .py file in workdir, return (rel_name, contents)."""
    if not workdir or not code_src:
        return None
    stripped = code_src.strip()
    if not stripped or len(stripped) > 500:
        return None
    raw_path = ""
    for pat in _LAUNCHER_PATTERNS:
        m = pat.search(stripped)
        if m:
            raw_path = m.group("path").strip()
            break
    if not raw_path:
        return None
    rel = raw_path[len("/work/"):] if raw_path.startswith("/work/") else raw_path
    if rel.startswith("./"):
        rel = rel[2:]
    if not rel or rel.startswith("/"):
        return None
    rel_parts = Path(rel).parts
    if not rel_parts or ".." in rel_parts or rel_parts[0] in ("parents", "_parents"):
        return None
    try:
        base = Path(workdir).resolve()
        candidate = (base / rel).resolve()
        rel_name = candidate.relative_to(base).as_posix()
        if not candidate.is_file():
            return None
        script_src = candidate.read_text(encoding="utf-8", errors="replace")
    except (OSError, ValueError):
        return None
    if not script_src.strip():
        return None
    return rel_name, script_src
_EXEC_EQ_FALSE_RE = re.compile(r"\b([a-zA-Z_][a-zA-Z0-9_]*)\s*==?\s*False\b", re.IGNORECASE)
_BENIGN_FALSE_IDENTIFIERS = frozenset(
    {
        "significant",
        "is_significant",
        "sig",
        "reject",
        "rejected",
        "converged",
        "reachable",
        "feasible",
        "optimal",
        "dominated",
        "improved",
        "better",
        "monotone",
        "unique",
        "reopened",
        "reopening",
        "consistent",
        "admissible",
        "solvable",
    }
)


def _format_kg_response(res: Any, max_chars: int = 4000, max_edges_per_node: int = 6) -> str:
    """Format a `query_graph` payload compactly so hub nodes don't trigger mid-JSON truncation."""
    from .store.kg import format_kg_payload

    return format_kg_payload(res, max_chars=max_chars, max_edges_per_node=max_edges_per_node)


def _exec_log_has_failure(log_text: str) -> bool:
    """Return True if the last container execution log contains an explicit check failure."""
    if not log_text:
        return False
    if _EXEC_FAIL_RE.search(log_text):
        return True
    for m in _EXEC_EQ_FALSE_RE.finditer(log_text):
        if m.group(1).lower() not in _BENIGN_FALSE_IDENTIFIERS:
            return True
    return False


_COMPACT_START_TURN = 10
_COMPACT_EVERY_TURNS = 8
_COMPACT_KEEP_RECENT_TURNS = 5
_COMPACT_ARG_MAX_CHARS = 400
_COMPACT_TOOL_OUT_MAX_CHARS = 650
_COMPACT_HEAD_CHARS = 300
_COMPACT_TAIL_CHARS = 200


def _compact_tool_history(messages: list[dict], *, keep_recent_turns: int = _COMPACT_KEEP_RECENT_TURNS) -> int:
    """Compact older tool-call arguments and tool outputs in-place, preserving recent turns.

    Leaves `messages[0:2]` (system + initial user prompt), the last `keep_recent_turns`
    tool turns, and all `load_skill` outputs verbatim. Returns total characters saved.
    """
    turn_indices = [
        i
        for i in range(2, len(messages))
        if messages[i].get("role") == "assistant" and messages[i].get("tool_calls")
    ]
    if len(turn_indices) <= keep_recent_turns:
        return 0
    cutoff = turn_indices[-keep_recent_turns]

    saved = 0
    call_names: dict[str, str] = {}
    for idx in range(2, cutoff):
        msg = messages[idx]
        role = msg.get("role")
        if role == "assistant" and msg.get("tool_calls"):
            for tc in msg["tool_calls"]:
                fn = tc.get("function") if isinstance(tc, dict) else None
                if not isinstance(fn, dict):
                    continue
                fn_name = str(fn.get("name") or "")
                tc_id = tc.get("id")
                if tc_id:
                    call_names[str(tc_id)] = fn_name
                raw_args = fn.get("arguments")
                if fn_name not in ("execute", "write") or not isinstance(raw_args, str) or len(raw_args) <= _COMPACT_ARG_MAX_CHARS:
                    continue
                try:
                    parsed = json.loads(raw_args)
                except (ValueError, TypeError):
                    continue
                if not isinstance(parsed, dict):
                    continue
                changed = False
                if fn_name == "execute" and isinstance(parsed.get("code"), str) and len(parsed["code"]) > _COMPACT_ARG_MAX_CHARS:
                    orig_len = len(parsed["code"])
                    parsed["code"] = f"# [compacted earlier execute script: {orig_len} chars]"
                    changed = True
                elif fn_name == "write" and isinstance(parsed.get("content"), str) and len(parsed["content"]) > _COMPACT_ARG_MAX_CHARS:
                    orig_len = len(parsed["content"])
                    parsed["content"] = f"[compacted earlier write content: {orig_len} chars]"
                    changed = True
                if changed:
                    new_args = json.dumps(parsed)
                    if len(new_args) < len(raw_args):
                        saved += len(raw_args) - len(new_args)
                        fn["arguments"] = new_args
        elif role == "tool":
            tc_id = str(msg.get("tool_call_id") or "")
            fn_name = call_names.get(tc_id, "tool")
            if fn_name == "load_skill":
                continue
            content = msg.get("content")
            if isinstance(content, str) and len(content) > _COMPACT_TOOL_OUT_MAX_CHARS:
                head = content[:_COMPACT_HEAD_CHARS].rstrip()
                tail = content[-_COMPACT_TAIL_CHARS:].lstrip()
                omitted = max(0, len(content) - len(head) - len(tail))
                compact = f"{head}\n...[compacted {omitted:,} chars from earlier {fn_name} output]...\n{tail}"
                if len(compact) < len(content):
                    saved += len(content) - len(compact)
                    msg["content"] = compact
    return saved


def _call_with_llm_overrides(
    fn,
    *args,
    max_tokens: int | None = None,
    reasoning_effort: str | None = None,
    **kwargs,
):
    """Invoke `fn(*args, **kwargs)`, forwarding max_tokens/reasoning_effort only if supported."""
    extra: dict = {}
    if max_tokens is not None or reasoning_effort is not None:
        try:
            params = inspect.signature(fn).parameters
            has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
            if max_tokens is not None and (has_varkw or "max_tokens" in params):
                extra["max_tokens"] = max_tokens
            if reasoning_effort is not None and (has_varkw or "reasoning_effort" in params):
                extra["reasoning_effort"] = reasoning_effort
        except (TypeError, ValueError):
            pass
    return fn(*args, **kwargs, **extra)


class AgentHarness:
    def __init__(self, cfg: AgentConfig, name: str = "agent", workdir: str | None = None) -> None:
        self.cfg = cfg
        self.name = name
        self.workdir = normalize_workdir(workdir)
        self.agent_uid = self._load_or_create_identity()
        self.budget = Budget(pricing=self.cfg.pricing)
        self.api_key = str(getattr(cfg, "daemon_api_key", "") or "").strip()
        self.usage = UsageReporter(cfg.daemon_endpoint, api_key=self.api_key)
        self.budget.on_record = lambda inp, out, cost, model: self.usage.push(inp, out, cost, model, self._current_tid)
        self.llm = LLMClient(cfg.llm, self.budget)
        self._local_llm_by_difficulty: dict[str, Any] = dict(cfg.llm_by_difficulty)
        self._llm_by_difficulty: dict[str, LLMClient] = {
            diff: LLMClient(lcfg, self.budget) for diff, lcfg in cfg.llm_by_difficulty.items()
        }
        self.podman = PodmanRunner(cfg.podman)
        self.url = cfg.daemon_endpoint
        self._stop = False
        self._stop_ts = 0.0
        self._abort = False
        self.agent_types_by_id = {t.id: t for t in cfg.agent_types}
        self._current_tid: int | None = None
        self._current_workdir: str | None = None
        self._current_parent_workdirs: dict[str, str] = {}
        self._current_on_demand_skills: dict[str, dict[str, str]] = {}
        from .tools.mcp_client import ExternalMCPManager

        self._mcp_tools = ExternalMCPManager(getattr(cfg, "tools", None))
        self._stager = WorkspaceStager(self.workdir)
        self._dedup = ToolDedupGuard()
        self._last_ok_exec_log: str = ""
        self._last_exec_exit_code: int | None = None
        self._last_exec_output: str = ""
        self._lease_thread: threading.Thread | None = None
        self._agent_id: int | None = None
        self._llm_error_streak: int = 0
        self._llm_backoff_until: float = 0.0
        self._paused_podman_agent_type: str | None = None
        self._podman_probe_interval: float = 30.0
        self._podman_next_probe_at: float = 0.0

    def _persist_agent_id(self, agent_id: int | None) -> None:
        """Record the daemon-assigned numeric id alongside the uid in the identity file."""
        persist_uid(self.workdir, ".erebor_agent_id", self.agent_uid, agent_id)

    def _load_or_create_identity(self) -> str:
        """Return the agent's persistent unique id, anchored to its run directory.

        Read/creates {workdir}/.erebor_agent_id so a restarted agent launched from the
        same directory keeps the same id (and thus the same daemon agent row).
        """
        return load_or_create_uid(self.workdir, ".erebor_agent_id")

    def _ping_llm(self) -> None:
        """Report LLM reachability once at startup (non-fatal)."""
        if not self.cfg.llm.api_key:
            console(
                f"erebor-agent {self.name}: no LLM api_key configured ({self.cfg.llm.base_url}); "
                "using placeholder results (set api_key for real research)"
            )
            return
        try:
            self.llm.ping(timeout=min(8.0, max(3.0, self.cfg.llm.timeout / 4)))
            console(f"erebor-agent {self.name}: LLM reachable at {self.cfg.llm.base_url} ({self.cfg.llm.model})")
        except LLMConnectionError as exc:
            console(
                f"erebor-agent {self.name}: WARNING — cannot reach LLM at {exc.base_url}; "
                "agents will fail tasks until it is back up"
            )
            log.warning("agent %s could not reach LLM at startup: %s", self.name, exc)
        except Exception as exc:  # noqa: BLE001
            console(f"erebor-agent {self.name}: WARNING — LLM ping failed ({type(exc).__name__}: {exc})")
            log.warning("agent %s LLM ping failed: %s", self.name, exc)

    def stop(self) -> None:
        self._stop = True

    def shutdown(self) -> None:
        self._stop = True
        self.usage.stop()

    async def _act(self, c: EreborClient, tid: int, stage: str, message: str = "", detail: str = "") -> None:
        if stage in ("retry", "nudge", "error", "stopped"):
            log.warning("task #%s [%s] %s", tid, stage, message)
        elif stage == "result" or (stage == "tool" and "hit tool-call cap" in message):
            log.info("task #%s [%s] %s", tid, stage, message)
        try:
            await c.tool("report_activity", task_id=tid, stage=stage, message=message, detail=detail)
        except Exception as exc:  # noqa: BLE001
            log.debug("report_activity failed for task #%s: %s", tid, exc)

    async def _save(self, c: EreborClient, tid: int, name: str, content: str, kind: str = "text") -> None:
        try:
            await c.tool("save_artefact", task_id=tid, name=name, content=content, kind=kind)
        except Exception as exc:  # noqa: BLE001
            log.debug("save_artefact(%s) failed for task #%s: %s", name, tid, exc)

    def _start_lease(self, tid: int, ttl: float) -> None:
        """While this agent owns a task, renew the lease from a background thread so the task
        is only reclaimable if the agent actually dies (lease lapses) rather than on a slow step."""
        self._stop_lease()
        self._current_tid = tid
        interval = max(1.0, float(ttl) / 4.0)

        def _loop() -> None:
            while not self._stop and self._current_tid == tid:
                try:
                    call_tool_sync(self.url, "renew_lease", api_key=self.api_key, task_id=tid, agent_id=self.agent_uid)
                except Exception as exc:  # noqa: BLE001
                    log.debug("renew_lease failed for task #%s: %s", tid, exc)
                time.sleep(interval)

        self._lease_thread = threading.Thread(target=_loop, daemon=True)
        self._lease_thread.start()

    def _stop_lease(self) -> None:
        self._current_tid = None
        self._lease_thread = None

    @staticmethod
    def _resume_context(claimed: dict) -> str:
        """Build a resume/dependency hint so the agent builds on prior or parent work.

        Includes verified parent task outputs (`parent_results`), recovered partial output from
        a crashed agent (`recovered`), or prior attempt output seeded via `resume_context`.
        """
        parts: list[str] = []
        parents = claimed.get("parent_results") or []
        if parents:
            p_blocks = [
                f"### Parent Task #{p.get('id')}: {p.get('title') or ''}\n{(p.get('result') or '').strip()[-RESUME_CONTEXT_CHARS:]}"
                for p in parents
                if (p.get("result") or "").strip()
            ]
            if p_blocks:
                parts.append(
                    "Verified findings from parent dependency task(s) (use these directly to complete this task):\n"
                    + "\n\n".join(p_blocks)
                )
        pdirs = claimed.get("parent_workdirs") or {}
        if pdirs:
            mounted = ", ".join(f"/work/parents/task-{pid}" for pid in sorted(pdirs))
            parts.append(f"Parent task artefact directories mounted read-only in Podman: {mounted}")
        if claimed.get("recovered"):
            prior_text = "".join(claimed.get("prior_transcript") or [])
            prior_arts = ", ".join(claimed.get("prior_artefacts") or [])
            if prior_text:
                parts.append("Partial prior output:\n" + prior_text[-RESUME_CONTEXT_CHARS:])
            if prior_arts:
                parts.append("Existing artefacts: " + prior_arts)
        resume = claimed.get("resume_context") or ""
        if resume and resume.strip():
            parts.append("Continue from the previous attempt's work:\n" + resume.strip()[-RESUME_CONTEXT_CHARS:])
        if claimed.get("followup_of") and claimed.get("followup_depth"):
            parts.append(f"NOTE: this is follow-up #{claimed.get('followup_depth')} of task #{claimed.get('followup_of')}.")
        return "\n\n".join(parts)

    async def _download_artefact_to(self, c: EreborClient, task_id: int, name: str, dest_dir: str) -> bool:
        return await self._stager.download_artefact(c, task_id, name, dest_dir)

    async def _stage_workspace(
        self, c: EreborClient, tid: int, claimed: dict
    ) -> tuple[str, dict[str, str], dict[str, float]]:
        self._stager.base_workdir = self.workdir
        return await self._stager.stage(c, tid, claimed)

    async def _upload_staged_artefacts(
        self, c: EreborClient, tid: int, stage_dir: str, initial_mtimes: dict[str, float]
    ) -> None:
        await self._stager.upload_modified(c, tid, stage_dir, initial_mtimes)

    async def _handle_llm_connection_error(
        self,
        c: EreborClient,
        tid: int,
        exc: LLMConnectionError,
        llm_client: LLMClient | None = None,
    ) -> None:
        self._llm_error_streak += 1
        if exc.is_fatal_auth_or_quota:
            backoff = min(300.0, 30.0 * (2 ** (self._llm_error_streak - 1)))
            try:
                await c.tool("pause_run", reason=str(exc)[:240], auto=True)
            except Exception as pause_exc:  # noqa: BLE001
                log.debug("pause_run after fatal LLM error failed: %s", pause_exc)
            self._paused_llm_client = llm_client or self.llm
            self._llm_probe_interval = 30.0
            self._llm_next_probe_at = time.time() + 30.0
            console(
                f"erebor-agent {self.name}: FATAL LLM AUTH/QUOTA ERROR ({exc.status_code or '401/402/403'}) — "
                f"auto-paused run; polling LLM every 30s to auto-resume: {exc}"
            )
        else:
            backoff = min(120.0, 5.0 * (2 ** (self._llm_error_streak - 1)))
            console(
                f"erebor-agent {self.name}: LLM COMMUNICATION FAILED — cannot reach {exc.base_url} "
                f"(backing off {backoff:.0f}s): {exc}"
            )
        self._llm_backoff_until = time.time() + backoff
        log.warning("agent %s could not reach LLM for task %s (backoff=%.0fs): %s", self.name, tid, backoff, exc)
        await self._act(c, tid, "error", f"LLM unreachable: {exc}")

    async def _maybe_poll_llm_recovery(self, c: EreborClient) -> bool:
        """While auto-paused after an LLM error, periodically ping the LLM and auto-resume once reachable."""
        client = getattr(self, "_paused_llm_client", None)
        if client is None:
            return False
        now = time.time()
        if now < getattr(self, "_llm_next_probe_at", 0.0):
            return False
        try:
            run = _loads(await c.resource("erebor://run")) or {}
        except Exception:  # noqa: BLE001
            self._llm_next_probe_at = now + 15.0
            return False
        if run.get("status") != "paused" or not run.get("auto_paused"):
            # Already resumed manually, or paused manually by the operator — stop probing.
            self._paused_llm_client = None
            return False
        try:
            await asyncio.to_thread(client.ping, 10.0)
        except Exception as exc:  # noqa: BLE001
            next_iv = min(60.0, max(15.0, float(getattr(self, "_llm_probe_interval", 30.0))))
            self._llm_next_probe_at = time.time() + next_iv
            log.info(
                "agent %s LLM recovery probe still failing (%s); retrying in %.0fs",
                self.name,
                exc,
                next_iv,
            )
            return False

        # LLM responded cleanly — auto-resume the run (auto_only=True guards manual pauses).
        reason = f"LLM recovered ({client.config.model} @ {client.config.base_url})"
        try:
            res = _loads(await c.tool("resume_run", reason=reason, auto_only=True)) or {}
        except Exception as exc:  # noqa: BLE001
            log.warning("agent %s resume_run after LLM recovery failed: %s", self.name, exc)
            self._llm_next_probe_at = time.time() + 15.0
            return False
        self._paused_llm_client = None
        self._llm_error_streak = 0
        self._llm_backoff_until = 0.0
        if res.get("resumed"):
            console(f"erebor-agent {self.name}: {reason} — auto-resumed run")
            log.info("agent %s %s — auto-resumed run", self.name, reason)
        return bool(res.get("resumed"))

    async def _run_once(self, c: EreborClient) -> bool:
        claim_kw: dict = {"agent_id": self.agent_uid}
        if self.cfg.allowed_types:
            claim_kw["allowed_types"] = list(self.cfg.allowed_types)
        if self.cfg.allowed_difficulties:
            claim_kw["allowed_difficulties"] = list(self.cfg.allowed_difficulties)
        claimed = _loads(await c.tool("claim_task", **claim_kw))
        if not (claimed and claimed.get("claimed")):
            return False
        if claimed.get("agent_types"):
            self._merge_daemon_agent_types(claimed["agent_types"])
        if claimed.get("tools"):
            await self._merge_daemon_tools(claimed["tools"])
        if isinstance(claimed.get("agent_llm_by_difficulty"), dict) and claimed["agent_llm_by_difficulty"]:
            self._merge_daemon_llm_by_difficulty(claimed["agent_llm_by_difficulty"])
        task = claimed["task"]
        tid = task["id"]
        diff = normalize_difficulty(task.get("difficulty"))
        llm_client, llm_cfg = self._llm_for_task(task)
        workdir, local_parent_dirs, initial_mtimes = await self._stage_workspace(c, tid, claimed)
        self._current_workdir = workdir
        self._current_parent_workdirs = local_parent_dirs
        if local_parent_dirs:
            claimed["parent_workdirs"] = local_parent_dirs
        console(f"erebor-agent {self.name}: claimed #{tid} [{diff}] '{task['title']}' (model={llm_cfg.model} workdir={workdir})", to_log=False)
        log.info("agent %s claimed task %s [%s] model=%s (%s)", self.name, tid, diff, llm_cfg.model, task["title"])
        await self._act(c, tid, "claim", f"{self.name} claimed task [{diff}] (model={llm_cfg.model})", task["title"])
        ttl = float(claimed.get("lease_ttl", 240.0))
        self._start_lease(tid, ttl)
        resume = self._resume_context(claimed)
        if claimed.get("recovered"):
            console(f"erebor-agent {self.name}: recovered #{tid} from a prior agent; resuming prior work")

        # 2. search prior context
        context = []
        if llm_cfg.api_key:
            hits = _loads(await c.tool("search_context", query=task["description"], k=4)) or []
            context = hits
            await self._act(c, tid, "search", f"found {len(hits)} prior context hit(s)")

        submitted = False
        failed = False
        llm_failed = False
        draft: str | None = None
        try:
            # 3+4. build the response from the LLM, then run produced code in-container
            t0 = time.time()
            result_text = await self._work(c, task, tid, context, resume)
            elapsed = time.time() - t0
            if not result_text.strip():
                result_text = "(agent produced no result)"
            draft = result_text
            await self._upload_staged_artefacts(c, tid, workdir, initial_mtimes)
            uploaded = True
            await self._save(c, tid, "result.md", result_text, "markdown")
            await self._act(c, tid, "result", f"result ready ({len(result_text)} chars, {elapsed:.1f}s)", "")
            if self._stop:
                # Closing with finished work in hand: hand it off as an artefact, don't mark complete.
                console(f"erebor-agent {self.name}: closing; releasing #{tid} with work for another agent")
            else:
                resp = _loads(await c.tool("submit_result", task_id=tid, result=result_text))
                if not (resp or {}).get("ok", True):
                    raise RuntimeError((resp or {}).get("error") or "submit_result rejected")
                submitted = True
                self._llm_error_streak = 0
                self._llm_backoff_until = 0.0
                console(f"erebor-agent {self.name}: completed #{tid} in {elapsed:.1f}s", to_log=False)
                log.info("agent %s completed task %s in %.1fs", self.name, tid, elapsed)
        except LLMConnectionError as exc:
            await self._handle_llm_connection_error(c, tid, exc, llm_client=llm_client)
            llm_failed = True
        except PodmanError as exc:
            if not locals().get("uploaded") and "workdir" in locals() and "initial_mtimes" in locals():
                await self._safe_upload_staged(c, tid, workdir, initial_mtimes)
            if exc.is_image_error or exc.is_infra_error:
                # Worker/host Podman image or runtime error: release the task back to queued
                # instead of poisoning the task as failed, and back off this worker.
                self._llm_error_streak += 1
                backoff = min(120.0, 10.0 * (2 ** (self._llm_error_streak - 1)))
                self._llm_backoff_until = time.time() + backoff
                if exc.is_image_error:
                    try:
                        await c.tool("pause_run", reason=f"Podman image error: {exc}"[:240], auto=True)
                    except Exception as pause_exc:  # noqa: BLE001
                        log.debug("pause_run after PodmanImageError failed: %s", pause_exc)
                    self._paused_podman_agent_type = str(task.get("required_agent_type") or "default")
                    self._podman_next_probe_at = time.time() + self._podman_probe_interval
                    console(
                        f"erebor-agent {self.name}: PODMAN IMAGE ERROR on #{tid} — "
                        f"releasing task, auto-pausing run, and polling every 30s to auto-resume: {exc}"
                    )
                else:
                    console(
                        f"erebor-agent {self.name}: PODMAN INFRA ERROR on #{tid} — "
                        f"releasing task (not marking failed) and backing off {backoff:.0f}s: {exc}"
                    )
                log.warning(
                    "agent %s hit podman infra/image error on task %s (releasing, backoff=%.0fs): %s",
                    self.name,
                    tid,
                    backoff,
                    exc,
                )
                await self._act(c, tid, "error", f"{type(exc).__name__}: {exc}")
                llm_failed = True
            else:
                console(f"erebor-agent {self.name}: FAILED #{tid}: {type(exc).__name__}: {exc}")
                log.warning("agent %s failed task %s: %s", self.name, tid, exc)
                await self._act(c, tid, "error", f"{type(exc).__name__}: {exc}")
                await c.tool("mark_failed", task_id=tid, detail=str(exc)[:500])
                failed = True
        except Exception as exc:  # noqa: BLE001
            if not locals().get("uploaded") and "workdir" in locals() and "initial_mtimes" in locals():
                await self._safe_upload_staged(c, tid, workdir, initial_mtimes)
            console(f"erebor-agent {self.name}: FAILED #{tid}: {type(exc).__name__}: {exc}")
            log.warning("agent %s failed task %s: %s", self.name, tid, exc)
            await self._act(c, tid, "error", f"{type(exc).__name__}: {exc}")
            await c.tool("mark_failed", task_id=tid, detail=str(exc)[:500])
            failed = True
        finally:
            self._stop_lease()
            if not submitted and not failed:
                # We are closing (or hit an LLM transport blip) with unfinished work: persist a partial
                # result as an artefact and return the task to the queue so another agent can continue.
                partial = draft if draft and draft.strip() else None
                await c.tool("release_task", task_id=tid, actor=self.name, partial_result=partial)
                await self._act(c, tid, "released", f"{self.name} released task for another agent")
                console(f"erebor-agent {self.name}: released #{tid} (unfinished work saved, task requeued)")
        return not llm_failed

    def _build_initial_messages(self, task: dict, context: list, resume: str = "") -> tuple[list[dict], list[dict]]:
        from .prompts.agent import compose_agent_system_prompt
        from .skills import collect_on_demand_skills

        atype_cfg = self.agent_types_by_id.get(task.get("required_agent_type") or "")
        wired = list(getattr(atype_cfg, "skills", None) or []) if atype_cfg is not None else []
        disabled = list(getattr(atype_cfg, "disabled_skills", None) or []) if atype_cfg is not None else []

        self._current_on_demand_skills = collect_on_demand_skills(
            synced_skills=getattr(atype_cfg, "available_skills", None) if atype_cfg is not None else None,
            wired_skills=wired,
            disabled_skills=disabled,
            scan_local=False,
        )
        retry_skill_block = ""
        if (
            (task.get("required_agent_type") or "") in ("code", "planner")
            and int(task.get("requeue_count") or 0) >= 1
            and "root-cause-debugger" in self._current_on_demand_skills
        ):
            rcd = self._current_on_demand_skills.pop("root-cause-debugger")
            rcd_body = str(rcd.get("content") or "").strip()
            if rcd_body:
                retry_skill_block = f"AUTO-INJECTED RETRY SKILL (root-cause-debugger)\n{rcd_body}"
        from .config import AgentPromptsConfig

        system = compose_agent_system_prompt(
            agent_type=atype_cfg,
            prompts_cfg=AgentPromptsConfig(dir=""),
            skills_cfg=None,
            base_dir=self.cfg.config_dir or self.workdir,
            on_demand_catalog=self._current_on_demand_skills,
        )
        if retry_skill_block:
            system = f"{system}\n\n{retry_skill_block}"
        atype_id = task.get("required_agent_type") or (atype_cfg.id if atype_cfg else None)
        atype_tools = list(getattr(atype_cfg, "tools", None) or []) if atype_cfg is not None else []
        referenced_servers = {
            tname
            for at in self.agent_types_by_id.values()
            for tname in (getattr(at, "tools", None) or [])
            if tname in self._mcp_tools.servers
        }
        mcp_guide = self._mcp_tools.prompt_guide_for(
            atype_id,
            agent_type_tools=atype_tools,
            referenced_servers=referenced_servers,
        )
        if mcp_guide:
            system = f"{system}\n\n{mcp_guide}"
        messages: list[dict] = [
            {"role": "system", "content": system},
            {
                "role": "user",
                "content": AGENT_TASK_USER_TEMPLATE.format(
                    title=task["title"],
                    description=task["description"],
                    context=_format_search_hits_json(context, max_chars=max(RESUME_CONTEXT_CHARS, 6000)),
                    resume=resume,
                ),
            },
        ]
        tools = (
            spec_for(atype_cfg, self.cfg.tools, include_load_skill=bool(self._current_on_demand_skills))
            if atype_cfg
            else []
        )
        mcp_schemas = self._mcp_tools.schemas_for(
            atype_id,
            agent_type_tools=atype_tools,
            referenced_servers=referenced_servers,
        )
        if mcp_schemas:
            tools = list(tools) + mcp_schemas
        return messages, tools

    async def _execute_tool_calls(
        self, c: EreborClient, tid: int, task: dict, result: str, tool_calls: list, messages: list[dict]
    ) -> tuple[bool, bool]:
        messages.append(
            {
                "role": "assistant",
                "content": result,
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.name, "arguments": json.dumps(tc.arguments)},
                    }
                    for tc in tool_calls
                ],
            }
        )
        ran_exec_turn = False
        wrote_code_turn = False
        for tc in tool_calls:
            out = await self._run_llm_tool(c, tid, task, tc.name, tc.arguments)
            if not self._dedup.last_blocked:
                if tc.name == "execute":
                    ran_exec_turn = True
                    wrote_code_turn = False
                elif tc.name == "write":
                    wpath = str((tc.arguments or {}).get("path") or "").strip().lower()
                    if not wpath or wpath.endswith((".py", ".sh")):
                        wrote_code_turn = True
            if tc.name == "load_skill":
                skill_name = str(tc.arguments.get("name") or "").strip()
                if skill_name and not out.startswith("ERROR:"):
                    await self._act(c, tid, "skill", f"loaded skill '{skill_name}' ({len(out)} chars)", detail=skill_name)
                    log.info("agent %s task #%d loaded skill '%s' (%d chars)", self.name, tid, skill_name, len(out))
                else:
                    await self._act(c, tid, "tool", f"load_skill({skill_name}) -> error ({len(out)} chars)")
                console(f"  -> skill load_skill({skill_name!r}) -> {len(out)} chars")
            else:
                label = f"podman/{tc.name}" if tc.name == "execute" else tc.name
                await self._act(c, tid, "tool", f"{label} -> {len(out)} chars")
                console(f"  -> tool {label}({json.dumps(tc.arguments)[:80]}) -> {len(out)} chars")
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": out})
        return ran_exec_turn, wrote_code_turn

    async def _maybe_run_inline_code(
        self, c: EreborClient, tid: int, task: dict, result: str, messages: list[dict]
    ) -> bool:
        code = self._extract_code(result)
        if not code:
            return False
        await self._save(c, tid, "main.py", code, "code")
        run = await asyncio.to_thread(
            self.podman.run_script, code, task.get("required_agent_type"), self._current_workdir or self.workdir
        )
        self._last_exec_exit_code = run.exit_code
        self._last_exec_output = f"exit_code: {run.exit_code}\n{run.stderr or run.stdout}"
        await self._save(c, tid, "exec_stdout.txt", run.stdout or "(no stdout)", "log")
        await self._save(c, tid, "exec_stderr.txt", run.stderr or "(no stderr)", "log")
        await self._act(c, tid, "exec", f"code exit={run.exit_code}", "")
        messages.append({"role": "assistant", "content": result})
        messages.append(
            {
                "role": "user",
                "content": AGENT_INLINE_CODE_FOLLOWUP_TEMPLATE.format(
                    exit_code=run.exit_code,
                    stdout=run.stdout[:3000],
                    stderr=run.stderr[:2000],
                ),
            }
        )
        return True

    async def _preflight_podman_images(self, c: EreborClient) -> None:
        """Verify explicitly configured Podman images exist locally at startup; auto-pause if missing."""
        images = getattr(self.cfg.podman, "images", None) or {}
        if not images:
            return
        checked: set[str] = set()
        for atype, img in images.items():
            img_clean = str(img or "").strip()
            if not img_clean or img_clean in checked:
                continue
            checked.add(img_clean)
            try:
                await asyncio.to_thread(self.podman.check_image, atype)
                console(f"erebor-agent {self.name}: Podman image verified ({atype}={img_clean})")
            except PodmanError as exc:
                console(
                    f"erebor-agent {self.name}: PODMAN PREFLIGHT FAILED ({atype}={img_clean}) — "
                    f"auto-pausing run and polling every 30s until image is available: {exc}"
                )
                log.error("agent %s podman preflight failed (%s=%s): %s", self.name, atype, img_clean, exc)
                try:
                    await c.tool("pause_run", reason=f"Podman image preflight failed: {exc}"[:240], auto=True)
                except Exception as pause_exc:  # noqa: BLE001
                    log.debug("pause_run after podman preflight failure failed: %s", pause_exc)
                self._paused_podman_agent_type = atype
                self._podman_next_probe_at = time.time() + self._podman_probe_interval
                return

    async def _maybe_poll_podman_recovery(self, c: EreborClient) -> bool:
        """While auto-paused after a PodmanImageError, periodically re-check the image and auto-resume."""
        atype = getattr(self, "_paused_podman_agent_type", None)
        if atype is None:
            return False
        now = time.time()
        if now < getattr(self, "_podman_next_probe_at", 0.0):
            return True
        try:
            run = _loads(await c.resource("erebor://run")) or {}
        except Exception:  # noqa: BLE001
            self._podman_next_probe_at = now + self._podman_probe_interval
            return True
        if run.get("status") != "paused" or not run.get("auto_paused"):
            self._paused_podman_agent_type = None
            return False
        try:
            await asyncio.to_thread(self.podman.check_image, atype)
        except PodmanError as exc:
            self._podman_next_probe_at = now + self._podman_probe_interval
            log.info("agent %s podman recovery probe still failing (%s); retry in %.0fs", self.name, exc, self._podman_probe_interval)
            return True
        try:
            res = _loads(await c.tool("resume_run", auto_only=True)) or {}
            if res.get("ok"):
                console(f"erebor-agent {self.name}: Podman image now available — auto-resumed run")
                log.info("agent %s auto-resumed run after Podman image recovery", self.name)
        except Exception as exc:  # noqa: BLE001
            log.warning("agent %s resume_run after Podman recovery failed: %s", self.name, exc)
        self._paused_podman_agent_type = None
        self._llm_error_streak = 0
        self._llm_backoff_until = 0.0
        return False

    def _llm_for_task(self, task: dict):
        """Return (llm_client, llm_cfg) selected for this task's difficulty."""
        diff = normalize_difficulty(task.get("difficulty"))
        llm = self._llm_by_difficulty.get(diff, self.llm)
        lcfg = self.cfg.llm_for_difficulty(diff) if diff in self._llm_by_difficulty else self.cfg.llm
        return llm, lcfg

    async def _work(self, c: EreborClient, task: dict, tid: int, context: list, resume: str = "") -> str:
        """Ask the LLM to perform the task. Produced code is executed in a podman container.
        If no LLM api_key is configured, fall back to a deterministic local result so the
        pipeline still runs end-to-end (real research requires an api_key)."""
        llm, llm_cfg = self._llm_for_task(task)
        if not llm_cfg.api_key:
            await self._act(c, tid, "synthetic", "no api_key; placeholder result")
            console(f"  -> no LLM api_key in {llm_cfg.base_url}; using placeholder result (set api_key for real research)")
            return self._synthetic_result(task, context)
        diff = normalize_difficulty(task.get("difficulty"))
        await self._act(
            c, tid, "llm_start",
            f"calling model {llm_cfg.model} [{diff}] (base={llm_cfg.base_url}, timeout={llm_cfg.timeout}s)",
        )
        self._dedup.reset()
        self._last_ok_exec_log = ""
        self._last_exec_exit_code = None
        self._last_exec_output = ""
        messages, tools = self._build_initial_messages(task, context, resume)
        use_tools = bool(tools)
        has_exec_tool = any(s.get("function", {}).get("name") == "execute" for s in tools)
        wrote_since_exec = False
        ran_exec = False
        exec_nudged = False
        fail_nudged = False
        raw_tool_nudged = False
        last_turn_had_tools = False
        gate_rejects = 0
        if use_tools:
            console(f"  -> tool-capable turn ({len(tools)} schema(s): {[s['function']['name'] for s in tools]})")

        result: str | None = None
        attempts = 0
        consecutive_empty = 0
        iters = 0
        tool_turns = 0
        max_tool_turns = self.cfg.max_tool_turns_for_difficulty(task.get("difficulty"))  # per-difficulty tool loop cap
        eff_reasoning: str | None = None
        eff_max_tokens: int | None = None

        def _adapt_for_length() -> str:
            nonlocal eff_reasoning, eff_max_tokens
            cur_r = eff_reasoning if eff_reasoning is not None else getattr(llm_cfg, "reasoning_effort", "")
            cur_m = eff_max_tokens if eff_max_tokens is not None else getattr(llm_cfg, "max_output_tokens", 8192)
            eff_reasoning = _step_down_reasoning(cur_r)
            eff_max_tokens = _bump_max_tokens(cur_m)
            return f"reasoning_effort={eff_reasoning} max_tokens={eff_max_tokens}"

        while iters < self.cfg.max_loop_iterations and tool_turns < max_tool_turns:
            if self._stop:
                await self._act(c, tid, "stopped", "shutdown requested; stopping work early", "")
                console(f"erebor-agent {self.name}: stopping work early (shutdown requested)")
                break
            attempts += 1
            t0 = time.time()
            tool_calls: list = []
            if use_tools:
                # Native tool-calling turn (non-streaming so tool_calls are clean).
                cr = await asyncio.to_thread(
                    _call_with_llm_overrides,
                    llm.chat_tools,
                    messages,
                    tools,
                    max_tokens=eff_max_tokens,
                    reasoning_effort=eff_reasoning,
                )
                result = cr.content or ""
                tool_calls = cr.tool_calls or []
                finish = getattr(llm, "last_finish_reason", "") or ""
                if not result.strip() and not tool_calls:
                    consecutive_empty += 1
                    adapt_note = ""
                    if finish == "length":
                        adapt_note = f" ({_adapt_for_length()})"
                        messages.append({"role": "user", "content": AGENT_LENGTH_RETRY_PROMPT})
                    await self._act(c, tid, "retry", f"empty model output (finish={finish}, streak={consecutive_empty}/3); retrying{adapt_note}")
                    if consecutive_empty >= 3 or attempts >= self.cfg.max_loop_iterations * 3:
                        break
                    continue
                consecutive_empty = 0
                elapsed_s = time.time() - t0
                if tool_calls:
                    t_names = ", ".join(tc.name for tc in tool_calls)
                    if result.strip():
                        done_msg = f"got {len(result)} chars + {len(tool_calls)} tool call(s) ({t_names}) in {elapsed_s:.1f}s"
                    else:
                        done_msg = f"requested {len(tool_calls)} tool call(s) ({t_names}) in {elapsed_s:.1f}s"
                else:
                    done_msg = f"got {len(result)} chars in {elapsed_s:.1f}s (finish={finish})"
                await self._act(c, tid, "llm_done", done_msg)
            else:
                if self.cfg.stream_transcript:
                    result = await self._llm_stream(
                        c, tid, messages, llm=llm, max_tokens=eff_max_tokens, reasoning_effort=eff_reasoning
                    )
                else:
                    result = await asyncio.to_thread(
                        _call_with_llm_overrides,
                        llm.chat,
                        messages,
                        max_tokens=eff_max_tokens,
                        reasoning_effort=eff_reasoning,
                    )
                    if getattr(llm, "last_from_reasoning", False):
                        result = ""
                fin = getattr(llm, "last_finish_reason", "") or ""
                await self._act(c, tid, "llm_done", f"got {len(result)} chars in {time.time()-t0:.1f}s (finish={fin})")
                if not (result or "").strip():
                    # Empty/truncated output: retry rather than burning a loop iteration.
                    consecutive_empty += 1
                    adapt_note = f" ({_adapt_for_length()})" if fin == "length" else ""
                    await self._act(c, tid, "retry", f"empty model output (finish={fin}, streak={consecutive_empty}/3); retrying{adapt_note}")
                    if consecutive_empty >= 3 or attempts >= self.cfg.max_loop_iterations * 3:
                        break
                    continue
                consecutive_empty = 0

            if tool_calls:
                last_turn_had_tools = True
                tool_turns += 1
                ran_exec_turn, wrote_code_turn = await self._execute_tool_calls(c, tid, task, result, tool_calls, messages)
                if ran_exec_turn:
                    ran_exec = True
                    wrote_since_exec = False
                elif wrote_code_turn:
                    wrote_since_exec = True
                if (
                    tool_turns >= _COMPACT_START_TURN
                    and (tool_turns - _COMPACT_START_TURN) % _COMPACT_EVERY_TURNS == 0
                ):
                    saved_chars = _compact_tool_history(messages, keep_recent_turns=_COMPACT_KEEP_RECENT_TURNS)
                    if saved_chars > 0:
                        await self._act(
                            c,
                            tid,
                            "compact",
                            f"compacted older tool history at turn {tool_turns} (saved ~{saved_chars // 4:,} est tokens)",
                        )
                dup_streak = self._dedup.consecutive_blocked
                if dup_streak >= 4:
                    await self._act(
                        c,
                        tid,
                        "nudge",
                        f"aborting duplicate tool loop after {dup_streak} consecutive blocked calls; finalizing",
                        "",
                    )
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                f"STOP calling duplicate tools ({dup_streak} blocked in a row). "
                                "Do not emit more tool calls; write your complete final deliverable now from what you have."
                            ),
                        }
                    )
                    break
                if dup_streak == 2:
                    await self._act(
                        c,
                        tid,
                        "nudge",
                        f"injecting user breaker after {dup_streak} consecutive duplicate tool calls",
                        "",
                    )
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                f"STOP REPEATING IDENTICAL TOOL CALLS (your last {dup_streak} calls were blocked as no-op duplicates). "
                                "Either edit the actual logic via `write` (do NOT create v2/v3 copies), run a distinct check, "
                                "or stop calling tools and write your final deliverable now."
                            ),
                        }
                    )
                if max_tool_turns >= 4 and tool_turns == max_tool_turns - 2:
                    await self._act(c, tid, "nudge", f"tool-budget warning ({tool_turns}/{max_tool_turns} turns used; 2 left)")
                    messages.append(
                        {
                            "role": "user",
                            "content": AGENT_TOOL_BUDGET_WARNING_TEMPLATE.format(used=tool_turns, limit=max_tool_turns),
                        }
                    )
                continue  # another model turn with tool results folded in

            last_turn_had_tools = False
            if use_tools and not raw_tool_nudged and re.search(r"<tool_call\b|<arg_key\b|</tool_call>", result or "", re.IGNORECASE):
                raw_tool_nudged = True
                await self._act(c, tid, "nudge", "nudging agent after raw <tool_call> markup in plain text")
                messages.append({"role": "assistant", "content": result})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "Your previous message emitted raw `<tool_call>` XML text instead of invoking a tool. "
                            "Use the structured tool-calling interface to execute tools, or write your complete final "
                            "deliverable in plain Markdown without `<tool_call>` tags."
                        ),
                    }
                )
                continue

            is_code_task = (task.get("required_agent_type") or "") == "code"
            if has_exec_tool and (wrote_since_exec or (is_code_task and not ran_exec)) and not exec_nudged:
                exec_nudged = True
                nudge = AGENT_EXEC_AFTER_WRITE_NUDGE if wrote_since_exec else AGENT_EXEC_REQUIRED_NUDGE
                await self._act(c, tid, "nudge", "nudging code agent to run execute before finishing")
                messages.append({"role": "assistant", "content": result})
                messages.append({"role": "user", "content": nudge})
                continue

            exec_nonzero = self._last_exec_exit_code is not None and self._last_exec_exit_code != 0
            if has_exec_tool and ran_exec and not fail_nudged and (exec_nonzero or _exec_log_has_failure(self._last_ok_exec_log)):
                fail_nudged = True
                if exec_nonzero:
                    await self._act(c, tid, "nudge", f"nudging agent to fix non-zero execute exit_code={self._last_exec_exit_code}")
                    nudge_msg = (
                        f"Your last `execute` call failed with non-zero exit_code={self._last_exec_exit_code}. "
                        "Do NOT submit a result with failing execution or Podman errors — load `root-cause-debugger` "
                        "(if available) or bisect on a minimal input, fix the code via `write`, and re-run `execute` "
                        "until it exits with exit_code: 0."
                    )
                else:
                    await self._act(c, tid, "nudge", "nudging agent to reconcile failing assertion/False in last execute log")
                    nudge_msg = AGENT_EXEC_RECONCILE_NUDGE
                messages.append({"role": "assistant", "content": result})
                messages.append({"role": "user", "content": nudge_msg})
                continue

            iters += 1
            ran_inline = False
            if not use_tools and "write code" in task.get("description", "").lower():
                ran_inline = await self._maybe_run_inline_code(c, tid, task, result, messages)
            if not ran_inline:
                messages.append({"role": "assistant", "content": result})
            if gate_rejects >= 1:
                # Already gave the agent one completion-gate retry; stop looping and submit.
                break
            await self._act(c, tid, "llm_start", f"checking task completion via {llm_cfg.model}")
            t_gate = time.time()
            gate_prompt = AGENT_COMPLETION_GATE_PROMPT
            if use_tools and not has_exec_tool:
                gate_prompt += AGENT_COMPLETION_GATE_NO_EXEC_NOTE
            done_resp = await asyncio.to_thread(
                _call_with_llm_overrides,
                llm.chat,
                messages + [{"role": "user", "content": gate_prompt}],
                max_tokens=256,
                reasoning_effort="low",
            )
            done = done_resp.strip().upper().lstrip("*_ ")
            from_reasoning = bool(getattr(llm, "last_from_reasoning", False))
            await self._act(c, tid, "llm_done", f"completion check: '{done[:40]}' in {time.time()-t_gate:.1f}s")
            # Only reject when the gate explicitly answers NO (not when the model emits
            # reasoning chatter or meta-commentary instead of a bare YES/NO).
            if not re.match(r"^NO\b", done) or from_reasoning:
                break
            gate_rejects += 1
            if not ran_inline:
                messages.append({"role": "user", "content": AGENT_CONTINUE_PROMPT})
        result = result or ""
        if tool_turns >= max_tool_turns:
            await self._act(c, tid, "tool", f"hit tool-call cap ({max_tool_turns}); finalizing with what we have", "")
        if (
            not self._stop
            and use_tools
            and has_exec_tool
            and tool_turns >= max_tool_turns
            and wrote_since_exec
            and self._last_exec_exit_code is not None
            and self._last_exec_exit_code != 0
        ):
            exec_only_tools = [s for s in tools if s.get("function", {}).get("name") == "execute"]
            if exec_only_tools:
                await self._act(
                    c,
                    tid,
                    "tool",
                    f"granting 1 execute grace turn to verify final-turn code edit (replacing stale exit_code={self._last_exec_exit_code})",
                    "",
                )
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "You modified code on your final tool turn after an earlier non-zero execution. "
                            "Call `execute` once right now to verify your updated script."
                        ),
                    }
                )
                cr_grace = await asyncio.to_thread(
                    _call_with_llm_overrides,
                    llm.chat_tools,
                    messages,
                    exec_only_tools,
                    max_tokens=eff_max_tokens,
                    reasoning_effort=eff_reasoning,
                )
                grace_calls = [tc for tc in (cr_grace.tool_calls or []) if tc.name == "execute"][:1]
                if grace_calls:
                    last_turn_had_tools = True
                    await self._execute_tool_calls(c, tid, task, cr_grace.content or "", grace_calls, messages)
        if self._stop:
            # Shutdown observed: return partial work now; _run_once releases the task.
            return result or ""
        if self._last_exec_exit_code is not None and self._last_exec_exit_code != 0:
            snippet = " ".join((self._last_exec_output or "").strip().split())[:400]
            if (task.get("required_agent_type") or "").strip().lower() == "planner":
                # Keep planner derivations/proofs even when a sanity assertion fails at the turn cap;
                # require the finalization pass to document the failing check rather than claiming pass.
                await self._act(
                    c,
                    tid,
                    "tool",
                    f"planner execution exited with exit_code={self._last_exec_exit_code}; preserving derivation with stderr caveat",
                    snippet,
                )
                messages.append({
                    "role": "user",
                    "content": (
                        f"NOTE: Your last container execution exited with non-zero exit_code={self._last_exec_exit_code} "
                        f"({snippet}). Do NOT claim that the failing check or assertion passed. "
                        "Preserve your full derivation and explicitly report this failing check, "
                        "the observed error or counterexample, and what remains unresolved."
                    ),
                })
                last_turn_had_tools = True
            else:
                raise PodmanError(
                    f"Container execution failed with non-zero exit_code={self._last_exec_exit_code}: {snippet}",
                    exit_code=self._last_exec_exit_code,
                    stderr=self._last_exec_output,
                )
        if (
            not last_turn_had_tools
            and len(result.strip()) >= 20
            and not re.search(r"<tool_call\b|<arg_key\b|</tool_call>", result, re.IGNORECASE)
        ):
            # Agent already produced a complete non-tool-call deliverable; skip redundant finalization call.
            return result
        if tool_turns > 0 or last_turn_had_tools or len(result.strip()) < 20:
            await self._act(c, tid, "llm_start", f"writing final result via {llm_cfg.model} (this call can take minutes)")
        else:
            return result
        t_fin = time.time()
        final = await asyncio.to_thread(
            _call_with_llm_overrides,
            llm.chat,
            messages + [{"role": "user", "content": AGENT_FINALIZE_PROMPT}],
            max_tokens=eff_max_tokens,
            reasoning_effort=eff_reasoning,
        )
        if getattr(llm, "last_from_reasoning", False):
            final = ""
        if not (final or "").strip():
            # Trim bulky tool outputs, step down reasoning_effort, and bump max_tokens so
            # the model doesn't exhaust its budget inside reasoning a second time.
            adapt_note = _adapt_for_length()
            await self._act(c, tid, "retry", f"finalization produced empty output; retrying ({adapt_note})")
            trimmed_msgs = [
                (
                    {**m, "content": str(m.get("content") or "")[:3000] + "\n...[trimmed for finalization]"}
                    if m.get("role") == "tool" and len(str(m.get("content") or "")) > 3000
                    else m
                )
                for m in messages
            ]
            final = await asyncio.to_thread(
                _call_with_llm_overrides,
                llm.chat,
                trimmed_msgs + [{"role": "user", "content": AGENT_FINALIZE_RECOVERY_PROMPT}],
                max_tokens=eff_max_tokens,
                reasoning_effort=eff_reasoning,
            )
            if getattr(llm, "last_from_reasoning", False):
                final = ""
        await self._act(c, tid, "llm_done", f"final result: {len(final)} chars in {time.time()-t_fin:.1f}s")
        return final if (final or "").strip() else result

    async def _call_query_graph(self, c: EreborClient, args: dict) -> str:
        try:
            res = _loads(
                await c.tool(
                    "query_graph",
                    query=str(args.get("query", "")),
                    kind=str(args.get("kind") or ""),
                    limit=int(args.get("limit") or 15),
                )
            )
            return _format_kg_response(res)
        except Exception as exc:  # noqa: BLE001
            return f"ERROR (query_graph): {type(exc).__name__}: {exc}"

    async def _call_search_context(self, c: EreborClient, args: dict) -> str:
        try:
            hits = _loads(
                await c.tool(
                    "search_context",
                    query=str(args.get("query", "")),
                    k=int(args.get("k") or 4),
                    agent_type=str(args.get("agent_type") or ""),
                )
            )
            return _format_search_hits_json(hits, max_chars=8000)
        except Exception as exc:  # noqa: BLE001
            return f"ERROR (search_context): {type(exc).__name__}: {exc}"

    async def _safe_upload_staged(
        self, c: EreborClient, tid: int, workdir: str, initial_mtimes: dict[str, float]
    ) -> None:
        """Best-effort staged artefact upload on error paths; never masks the primary failure."""
        try:
            await self._upload_staged_artefacts(c, tid, workdir, initial_mtimes)
        except Exception as exc:  # noqa: BLE001
            log.debug("best-effort staged upload failed for task #%s: %s", tid, exc)

    async def _persist_execute_log(self, c: EreborClient, tid: int, args: dict, out: str) -> None:
        """Persist ground-truth Podman execution log and executed script source for audit."""
        code_src = str(args.get("code", ""))
        if code_src.strip():
            resolved = _resolve_executed_script(code_src, self._current_workdir)
            if resolved is not None:
                rel_name, script_src = resolved
                await self._save(c, tid, rel_name, script_src, "code")
                launcher_line = " ".join(code_src.strip().splitlines())
                await self._save(c, tid, "last_execute.py", f"# launcher: {launcher_line}\n\n{script_src}", "code")
            else:
                await self._save(c, tid, "last_execute.py", code_src, "code")
        m_exit = re.match(r"^exit_code:\s*(-?\d+)\b", out or "")
        if m_exit:
            self._last_exec_exit_code = int(m_exit.group(1))
            self._last_exec_output = out
        is_ok = out.startswith("exit_code: 0")
        if is_ok and (
            not self._last_ok_exec_log
            or len(out) >= 500
            or len(out) >= len(self._last_ok_exec_log) // 2
        ):
            self._last_ok_exec_log = out
        if self._last_ok_exec_log and self._last_ok_exec_log != out:
            saved_log = (
                "=== LAST SUBSTANTIVE SUCCESSFUL EXECUTE (exit_code: 0) ===\n"
                f"{self._last_ok_exec_log}\n\n"
                "=== LATEST EXECUTE ===\n"
                f"{out}"
            )
        else:
            saved_log = out
        await self._save(c, tid, "last_execute.log", saved_log, "log")

    def _call_load_skill(self, args: dict) -> str:
        name = str(args.get("name") or "").strip()
        if not name:
            return "ERROR: load_skill requires a non-empty 'name'."
        entry = self._current_on_demand_skills.get(name)
        if entry is None:
            avail = ", ".join(sorted(self._current_on_demand_skills)) or "(none)"
            return f"ERROR: Unknown or unavailable skill '{name}'. Available on-demand skills: {avail}"
        return f"# Skill: {name}\n\n{entry['content']}"

    async def _run_llm_tool(self, c: EreborClient, tid: int, task: dict, name: str, args: dict) -> str:
        """Execute one LLM-requested tool call; returns a string for the model."""
        blocked = self._dedup.check_and_record(tid, name, args)
        if blocked is not None:
            return blocked
        if name == "load_skill":
            return self._call_load_skill(args)
        if self._mcp_tools.has_tool(name):
            return await self._mcp_tools.call_tool(name, args)
        if name == "query_graph":
            return await self._call_query_graph(c, args)
        if name == "search_context":
            return await self._call_search_context(c, args)

        from .tools import ToolConfig, ToolContext, run_tool

        tc = self.cfg.tools.get(name) or ToolConfig(name=name)
        ctx = ToolContext(
            agent_type=task.get("required_agent_type"),
            difficulty=task.get("difficulty"),
            workdir=self._current_workdir or self.workdir,
            parent_workdirs=self._current_parent_workdirs,
            runner=self.podman,
        )
        try:
            out = await asyncio.to_thread(run_tool, tc, ctx, args)
        except PodmanError:
            raise
        except Exception as exc:  # noqa: BLE001
            return f"ERROR ({name}): {type(exc).__name__}: {exc}"
        if name == "execute":
            await self._persist_execute_log(c, tid, args, out)
        return out

    async def _llm_stream(
        self,
        c: EreborClient,
        tid: int,
        messages: list,
        llm=None,
        max_tokens: int | None = None,
        reasoning_effort: str | None = None,
    ) -> str:
        """Stream the LLM response and push transcript deltas to the daemon near-live."""
        client = llm or self.llm
        q: queue.Queue = queue.Queue()
        holder: dict = {}
        done = threading.Event()

        def _run() -> None:
            try:
                holder["result"] = _call_with_llm_overrides(
                    client.chat_stream,
                    messages,
                    on_delta=lambda d: q.put(d),
                    max_tokens=max_tokens,
                    reasoning_effort=reasoning_effort,
                )
            except Exception as exc:  # noqa: BLE001
                holder["error"] = exc
            finally:
                done.set()

        threading.Thread(target=_run, daemon=True).start()

        async def _drain() -> None:
            buf: list[str] = []
            while not q.empty():
                try:
                    buf.append(q.get_nowait())
                except queue.Empty:
                    break
            if buf:
                chunk = "".join(buf)
                for i in range(0, len(chunk), 4000):
                    await c.tool("report_transcript", task_id=tid, delta=chunk[i : i + 4000])

        while not done.is_set() or not q.empty():
            if self._stop and self._current_tid == tid:
                # Shutdown requested: abandon the stream worker (daemon thread) and
                # return what we have; the current task gets released, not completed.
                break
            await _drain()
            await asyncio.sleep(0.3)
        await _drain()
        # On stop we abandon the worker without re-raising its error: the partial
        # output is what matters and the task will be released by the caller.
        if "error" in holder and not (self._stop and self._current_tid == tid):
            raise holder["error"]
        return holder.get("result", "")

    @staticmethod
    def _synthetic_result(task: dict, context: list) -> str:
        """Deterministic pseudo-result so the pipeline completes without an LLM key."""
        q = task.get("description") or task.get("title") or ""
        lines = [f"# {task.get('title')}", "", f"Question: {q}", ""]
        if context:
            lines.append("Relevant prior context:")
            for hit in context[:3]:
                lines.append(f"- {str(hit.get('text'))[:200]}")
            lines.append("")
        lines.append(
            "Findings: This task was processed by the swarm harness; no LLM api_key was configured, "
            "so this is a placeholder result. Configure an api_key in agent.toml to obtain a real research result."
        )
        return "\n".join(lines)

    @staticmethod
    def _extract_code(text: str) -> str | None:
        m = re.search(r"```(?:python)?\s*\n(.*?)\n```", text, re.DOTALL)
        return m.group(1) if m else None

    def _install_signal_handlers(self) -> None:
        def _handler(signum, _frame):  # noqa: ANN001
            now = time.monotonic()
            if self._stop:
                # Ignore duplicate signals delivered within 0.5s of the first Ctrl-C
                # (e.g. process-group SIGINT + supervisor forwarding).
                if now - self._stop_ts < 0.5:
                    return
                # Deliberate second signal while already stopping: abort the current task now.
                # Re-raise so KeyboardInterrupt/SIGTERM semantics propagate; the
                # task is released (partial work saved) in _run_once's finally.
                console(f"erebor-agent {self.name}: forced stop; aborting current task")
                self._abort = True
                raise KeyboardInterrupt
            self._stop = True
            self._stop_ts = now
            console(f"erebor-agent {self.name}: shutdown requested; finishing current task cleanly (press Ctrl-C again to abort)")

        try:
            signal.signal(signal.SIGTERM, _handler)
            signal.signal(signal.SIGINT, _handler)
        except ValueError:
            pass  # not the main thread

    def _merge_daemon_agent_types(self, raw_types: list[dict] | None) -> None:
        """Inherit [[agent_types]] published by the orchestrator via the daemon.
        Any type explicitly defined locally in agent.toml takes precedence."""
        if not isinstance(raw_types, list) or not raw_types:
            return
        local_ids = {t.id for t in self.cfg.agent_types}
        for raw in raw_types:
            if not isinstance(raw, dict) or not raw.get("id"):
                continue
            tid = str(raw["id"])
            if tid in local_ids:
                continue
            self.agent_types_by_id[tid] = AgentType(
                id=tid,
                name=str(raw.get("name") or tid),
                description=str(raw.get("description") or ""),
                system_prompt=str(raw.get("system_prompt") or ""),
                tools=list(raw.get("tools") or []),
                skills=list(raw.get("skills") or []),
                system_prompt_file=str(raw.get("system_prompt_file") or ""),
                replace_base_prompt=bool(raw.get("replace_base_prompt", False)),
                disabled_skills=list(raw.get("disabled_skills") or []),
                base_system_prompt=str(raw.get("base_system_prompt") or ""),
                append_system_prompt=str(raw.get("append_system_prompt") or ""),
                available_skills=list(raw.get("available_skills") or []),
            )

    async def _merge_daemon_tools(self, raw_tools: dict[str, dict] | None) -> None:
        """Inherit [tools.*] (builtin, http, mcp) published by the orchestrator via the daemon.

        Orchestrator-defined tools are authoritative; any new/changed `type = "mcp"` servers
        automatically run tool discovery.
        """
        if not isinstance(raw_tools, dict) or not raw_tools:
            return
        from .config import parse_tools
        from .tools.mcp_client import ExternalMCPManager

        remote_tools = parse_tools(raw_tools)
        prev_mcp = {k: v for k, v in self._mcp_tools.servers.items()}
        merged = {**self.cfg.tools, **remote_tools}
        self.cfg.tools = merged
        new_mcp = {k: v for k, v in merged.items() if getattr(v, "type", "") == "mcp"}
        if new_mcp != prev_mcp:
            self._mcp_tools = ExternalMCPManager(merged)
            if self._mcp_tools.servers:
                counts = await self._mcp_tools.discover_all()
                total = sum(counts.values())
                console(
                    f"erebor-agent {self.name}: discovered {total} external MCP tool(s) "
                    f"across {len(counts)} server(s) ({counts})"
                )

    def _merge_daemon_llm_by_difficulty(self, raw_map: dict[str, dict] | None) -> None:
        """Inherit [llm.easy|medium|hard] worker model configs published by the orchestrator via daemon.

        Any local `agent.toml` [llm.<difficulty>] overrides remain backwards-compatible and take precedence.
        """
        if not isinstance(raw_map, dict) or not raw_map:
            return
        from .config import deserialize_llm_by_difficulty

        daemon_llms = deserialize_llm_by_difficulty(raw_map, fallback_llm=self.cfg.llm)
        merged = {**daemon_llms, **self._local_llm_by_difficulty}
        if merged == self.cfg.llm_by_difficulty:
            return
        self.cfg.llm_by_difficulty = merged
        self._llm_by_difficulty = {
            diff: LLMClient(lcfg, self.budget) for diff, lcfg in merged.items()
        }
        summary = {d: c.model for d, c in merged.items()}
        log.info("agent %s synced per-difficulty LLM configs from daemon: %s", self.name, summary)

    def _merge_daemon_podman(self, daemon_podman: dict | None) -> None:
        """Inherit [podman] images/run_flags/timeout from the daemon (erebor.toml), with local agent.toml taking precedence."""
        if not isinstance(daemon_podman, dict):
            return
        d_images = {str(k).strip(): str(v).strip() for k, v in (daemon_podman.get("images") or {}).items() if str(v or "").strip()}
        d_flags = [str(f).strip() for f in (daemon_podman.get("run_flags") or []) if str(f or "").strip()]
        d_timeout = int(daemon_podman.get("timeout") or 120)
        d_timeouts = {
            normalize_difficulty(str(k)): int(v)
            for k, v in (daemon_podman.get("timeouts") or {}).items()
            if v is not None and int(v) > 0
        }
        local_images = {str(k).strip(): str(v).strip() for k, v in (self.cfg.podman.images or {}).items() if str(v or "").strip()}
        local_timeouts = {
            normalize_difficulty(str(k)): int(v)
            for k, v in (getattr(self.cfg.podman, "timeouts", {}) or {}).items()
            if v is not None and int(v) > 0
        }
        merged_images = {**d_images, **local_images}
        merged_flags = list(self.cfg.podman.run_flags) if self.cfg.podman.run_flags else list(d_flags)
        merged_timeout = self.cfg.podman.timeout if self.cfg.podman.timeout != 120 else d_timeout
        merged_timeouts = {**d_timeouts, **local_timeouts}
        if (
            merged_images != self.cfg.podman.images
            or merged_flags != self.cfg.podman.run_flags
            or merged_timeout != self.cfg.podman.timeout
            or merged_timeouts != (getattr(self.cfg.podman, "timeouts", {}) or {})
        ):
            self.cfg.podman = PodmanConfig(
                images=merged_images,
                run_flags=merged_flags,
                timeout=merged_timeout,
                timeouts=merged_timeouts,
            )
            self.podman = PodmanRunner(self.cfg.podman)

    async def run_forever(self) -> None:
        self._install_signal_handlers()
        self._ping_llm()
        if self._mcp_tools.servers:
            counts = await self._mcp_tools.discover_all()
            total = sum(counts.values())
            console(
                f"erebor-agent {self.name}: discovered {total} external MCP tool(s) "
                f"across {len(counts)} server(s) ({counts})"
            )
        async with EreborClient(self.url, api_key=self.api_key).connect() as c:
            reg = _loads(await c.tool(
                "register_agent",
                agent_type="generic",
                name=self.name,
                workdir=self.workdir,
                hostname=socket.gethostname(),
                agent_uid=self.agent_uid,
                pid=os.getpid(),
            ))
            if reg and reg.get("agent"):
                self._agent_id = reg["agent"].get("id")
                self._persist_agent_id(self._agent_id)
            if reg and reg.get("podman"):
                self._merge_daemon_podman(reg["podman"])
            if reg and isinstance(reg.get("pricing"), dict):
                self.budget.merge_pricing(reg["pricing"])
            if reg and reg.get("agent_types"):
                self._merge_daemon_agent_types(reg["agent_types"])
            if reg and reg.get("tools"):
                await self._merge_daemon_tools(reg["tools"])
            if reg and isinstance(reg.get("agent_llm_by_difficulty"), dict) and reg["agent_llm_by_difficulty"]:
                self._merge_daemon_llm_by_difficulty(reg["agent_llm_by_difficulty"])
            await self._preflight_podman_images(c)
            console(
                f"erebor-agent {self.name}: connected to daemon at {self.url} "
                f"[uid={self.agent_uid[:8]} id={self._agent_id} workdir={self.workdir}]"
            )
            log.info("agent %s connected to daemon at %s", self.name, self.url)
            while not self._stop:
                if await self._maybe_poll_llm_recovery(c):
                    await asyncio.sleep(0.1)
                    continue
                if await self._maybe_poll_podman_recovery(c):
                    await asyncio.sleep(1.0)
                    continue
                backoff_until = getattr(self, "_llm_backoff_until", 0.0)
                if backoff_until > time.time():
                    await asyncio.sleep(min(1.0, max(0.1, backoff_until - time.time())))
                    continue
                handled = await self._run_once(c)
                if not handled:
                    await asyncio.sleep(1.0)
                else:
                    await asyncio.sleep(0.1)
            self._stop_lease()
            self.usage.stop()
            console(f"erebor-agent {self.name}: stopped")