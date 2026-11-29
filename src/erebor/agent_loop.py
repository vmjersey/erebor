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
from .podman_runner import PodmanRunner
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


_EXEC_FAIL_RE = re.compile(
    r"(?:AssertionError|Traceback \(most recent call last\)|:\s*False\b|=\s*False\b|\bALL\s+PASS\b.*False|\bFAIL(?:ED)?\b|✗)",
    re.IGNORECASE,
)


def _format_kg_response(res: Any, max_chars: int = 4000, max_edges_per_node: int = 6) -> str:
    """Format a `query_graph` payload compactly so hub nodes don't trigger mid-JSON truncation."""
    if not isinstance(res, dict):
        return json.dumps(res, default=str)[:max_chars]
    nodes = res.get("nodes") or []
    stats = res.get("stats") or {}
    if not nodes:
        return f"KG ({stats.get('nodes', 0)} nodes, {stats.get('edges', 0)} edges): no matching entities."
    lines = [
        f"KG ({stats.get('nodes', len(nodes))} nodes, {stats.get('edges', 0)} edges; {len(nodes)} matched):"
    ]
    used = len(lines[0]) + 1
    shown = 0
    for n in nodes:
        if not isinstance(n, dict):
            continue
        tid = n.get("source_task_id")
        src_tag = f" [task #{tid}]" if tid else ""
        summ = (n.get("summary") or "").strip()
        head = f"- [{n.get('kind', '?')}] {n.get('name', '?')}{src_tag}" + (f": {summ}" if summ else "")
        block = [head]
        out_edges = n.get("outgoing") or []
        in_edges = n.get("incoming") or []
        for e in out_edges[:max_edges_per_node]:
            det = f" ({e['detail'][:60]})" if e.get("detail") else ""
            block.append(f"    -> {e.get('relation')} [{e.get('target_kind', '')}] {e.get('target')}{det}")
        if len(out_edges) > max_edges_per_node:
            block.append(f"    -> (+{len(out_edges) - max_edges_per_node} more outgoing)")
        for e in in_edges[:max_edges_per_node]:
            block.append(f"    <- {e.get('relation')} [{e.get('source_kind', '')}] {e.get('source')}")
        if len(in_edges) > max_edges_per_node:
            block.append(f"    <- (+{len(in_edges) - max_edges_per_node} more incoming)")
        chunk = "\n".join(block)
        if shown > 0 and used + len(chunk) + 40 > max_chars:
            lines.append(f"... (+{len(nodes) - shown} more matched nodes)")
            break
        lines.append(chunk)
        used += len(chunk) + 1
        shown += 1
    return "\n".join(lines)[:max_chars]


def _exec_log_has_failure(log_text: str) -> bool:
    """Return True if the last container execution log contains an explicit check failure."""
    return bool(log_text and _EXEC_FAIL_RE.search(log_text))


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
        self.usage = UsageReporter(cfg.daemon_endpoint)
        self.budget.on_record = lambda inp, out, cost, model: self.usage.push(inp, out, cost, model, self._current_tid)
        self.llm = LLMClient(cfg.llm, self.budget)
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
        self._seen_queries: set[tuple[str, str]] = set()
        self._seen_writes: set[tuple[str, str]] = set()
        self._seen_reads: set[tuple[str, str]] = set()
        self._last_ok_exec_log: str = ""
        self._lease_thread: threading.Thread | None = None
        self._agent_id: int | None = None

    def _identity_path(self) -> str:
        return os.path.join(self.workdir, ".erebor_agent_id")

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
        except Exception:  # noqa: BLE001
            pass

    async def _save(self, c: EreborClient, tid: int, name: str, content: str, kind: str = "text") -> None:
        try:
            await c.tool("save_artefact", task_id=tid, name=name, content=content, kind=kind)
        except Exception:  # noqa: BLE001
            pass

    def _start_lease(self, tid: int, ttl: float) -> None:
        """While this agent owns a task, renew the lease from a background thread so the task
        is only reclaimable if the agent actually dies (lease lapses) rather than on a slow step."""
        self._stop_lease()
        self._current_tid = tid
        interval = max(1.0, float(ttl) / 4.0)

        def _loop() -> None:
            while not self._stop and self._current_tid == tid:
                try:
                    call_tool_sync(self.url, "renew_lease", task_id=tid, agent_id=self.agent_uid)
                except Exception:  # noqa: BLE001
                    pass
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
        """Fetch a single artefact from the daemon over MCP and write it into `dest_dir` (preserving subpaths)."""
        import base64
        from pathlib import PurePosixPath

        raw = str(name or "").replace("\\", "/").strip().lstrip("/")
        parts = [p for p in PurePosixPath(raw).parts if p not in ("", ".", "..", "/")]
        if not parts:
            return False
        rel_name = "/".join(parts)
        try:
            resp = _loads(await c.tool("get_artefact", task_id=int(task_id), name=rel_name)) or {}
        except Exception:  # noqa: BLE001
            return False
        if not resp.get("ok"):
            return False
        dest = os.path.join(dest_dir, *parts)
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        enc = str(resp.get("encoding") or "utf-8").lower()
        content = resp.get("content") or ""
        try:
            if enc == "base64":
                with open(dest, "wb") as fh:
                    fh.write(base64.b64decode(content.encode("ascii")))
            else:
                with open(dest, "w", encoding="utf-8") as fh:
                    fh.write(str(content))
            return True
        except Exception:  # noqa: BLE001
            return False

    async def _stage_workspace(
        self, c: EreborClient, tid: int, claimed: dict
    ) -> tuple[str, dict[str, str], dict[str, float]]:
        """Create a local worker-side staging directory for task `tid` and sync prior + parent
        artefacts from the daemon over MCP (zero shared disk required between daemon and workers)."""
        stage_root = os.path.join(self.workdir, "staged", f"task-{tid}")
        os.makedirs(stage_root, exist_ok=True)

        # Download prior artefacts for this task (e.g. crash recovery / partial work)
        for aname in claimed.get("prior_artefacts") or []:
            await self._download_artefact_to(c, tid, str(aname), stage_root)

        # Snapshot initial mtimes recursively so we only upload newly created/modified files
        initial_mtimes: dict[str, float] = {}
        try:
            for root, dirs, files in os.walk(stage_root):
                dirs[:] = [d for d in dirs if d != "_parents" and not d.startswith(".")]
                for fn in files:
                    if fn.startswith("."):
                        continue
                    fp = os.path.join(root, fn)
                    rel = os.path.relpath(fp, stage_root).replace(os.sep, "/")
                    initial_mtimes[rel] = os.path.getmtime(fp)
        except OSError:
            pass

        # Download parent dependency artefacts into read-only-mounted local subdirectories
        local_parent_dirs: dict[str, str] = {}
        parents_root = os.path.join(stage_root, "_parents")
        for pid_str, pnames in (claimed.get("parent_artefacts") or {}).items():
            if not pnames:
                continue
            pdir = os.path.join(parents_root, f"task-{pid_str}")
            downloaded = 0
            for pname in pnames:
                if await self._download_artefact_to(c, int(pid_str), str(pname), pdir):
                    downloaded += 1
            if downloaded > 0:
                local_parent_dirs[str(pid_str)] = os.path.abspath(pdir)

        return os.path.abspath(stage_root), local_parent_dirs, initial_mtimes

    async def _upload_staged_artefacts(
        self, c: EreborClient, tid: int, stage_dir: str, initial_mtimes: dict[str, float]
    ) -> None:
        """Recursively upload newly created or modified files from the worker's staging directory
        back to the daemon via `save_artefact` over MCP."""
        import base64

        skip = {"result.md", "last_execute.log", "partial_result.md"}
        max_bytes = 2 * 1024 * 1024
        found: list[tuple[str, str]] = []
        try:
            for root, dirs, files in os.walk(stage_dir):
                dirs[:] = sorted(d for d in dirs if d != "_parents" and not d.startswith("."))
                for fn in sorted(files):
                    if fn.startswith("."):
                        continue
                    fp = os.path.join(root, fn)
                    rel = os.path.relpath(fp, stage_dir).replace(os.sep, "/")
                    if rel in skip:
                        continue
                    found.append((rel, fp))
        except OSError:
            return
        for rel, fp in found:
            if not os.path.isfile(fp):
                continue
            try:
                mtime = os.path.getmtime(fp)
                if rel in initial_mtimes and mtime <= initial_mtimes[rel]:
                    continue
                if os.path.getsize(fp) > max_bytes:
                    continue
                raw = open(fp, "rb").read()
            except OSError:
                continue
            ext = os.path.splitext(rel)[1].lower()
            kind = (
                "image" if ext in (".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg")
                else "code" if ext in (".py", ".sh", ".js", ".ts")
                else "markdown" if ext == ".md"
                else "text"
            )
            try:
                text = raw.decode("utf-8")
                await c.tool("save_artefact", task_id=tid, name=rel, content=text, kind=kind, encoding="utf-8")
            except UnicodeDecodeError:
                b64 = base64.b64encode(raw).decode("ascii")
                await c.tool("save_artefact", task_id=tid, name=rel, content=b64, kind=kind, encoding="base64")
            except Exception:  # noqa: BLE001
                pass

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
            self._llm_error_streak = getattr(self, "_llm_error_streak", 0) + 1
            fatal = exc.is_fatal_auth_or_quota
            if fatal:
                backoff = min(300.0, 30.0 * (2 ** (self._llm_error_streak - 1)))
                try:
                    await c.tool("pause_run", reason=str(exc)[:240])
                except Exception:  # noqa: BLE001
                    pass
                console(
                    f"erebor-agent {self.name}: FATAL LLM AUTH/QUOTA ERROR ({exc.status_code or '401/402/403'}) — "
                    f"auto-paused run and backing off {backoff:.0f}s: {exc}"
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
            llm_failed = True
        except Exception as exc:  # noqa: BLE001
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
        from .skills import load_skills

        atype_cfg = self.agent_types_by_id.get(task.get("required_agent_type") or "")
        system = AGENT_SYSTEM
        if atype_cfg and atype_cfg.system_prompt.strip():
            # Compose the universal output rules with the type-specific role/instructions.
            system = f"{AGENT_SYSTEM}\n\n{atype_cfg.system_prompt.strip()}"
        if atype_cfg and getattr(atype_cfg, "skills", None):
            skills_text = load_skills(atype_cfg.skills, base_dir=self.cfg.config_dir or self.workdir)
            if skills_text:
                system = f"{system}\n\n{skills_text}"
        messages: list[dict] = [
            {"role": "system", "content": system},
            {
                "role": "user",
                "content": AGENT_TASK_USER_TEMPLATE.format(
                    title=task["title"],
                    description=task["description"],
                    context=json.dumps(context, indent=2)[:RESUME_CONTEXT_CHARS],
                    resume=resume,
                ),
            },
        ]
        tools = spec_for(atype_cfg, self.cfg.tools) if atype_cfg else []
        return messages, tools

    async def _execute_tool_calls(
        self, c: EreborClient, tid: int, task: dict, result: str, tool_calls: list, messages: list[dict]
    ) -> None:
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
        for tc in tool_calls:
            out = await self._run_llm_tool(c, tid, task, tc.name, tc.arguments)
            label = f"podman/{tc.name}" if tc.name == "execute" else tc.name
            await self._act(c, tid, "tool", f"{label} -> {len(out)} chars")
            console(f"  -> tool {label}({json.dumps(tc.arguments)[:80]}) -> {len(out)} chars")
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": out})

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
        self._seen_queries = set()
        self._seen_writes = set()
        self._seen_reads = set()
        self._last_ok_exec_log = ""
        messages, tools = self._build_initial_messages(task, context, resume)
        use_tools = bool(tools)
        has_exec_tool = any(s.get("function", {}).get("name") == "execute" for s in tools)
        wrote_since_exec = False
        ran_exec = False
        exec_nudged = False
        fail_nudged = False
        gate_rejects = 0
        if use_tools:
            console(f"  -> tool-capable turn ({len(tools)} schema(s): {[s['function']['name'] for s in tools]})")

        result: str | None = None
        attempts = 0
        consecutive_empty = 0
        iters = 0
        tool_turns = 0
        max_tool_turns = int(self.cfg.max_tool_turns or 0) or max(3, self.cfg.max_loop_iterations * 3)  # cap runaway tool loops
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
                tool_turns += 1
                for tc in tool_calls:
                    if tc.name == "write":
                        wrote_since_exec = True
                    elif tc.name == "execute":
                        ran_exec = True
                        wrote_since_exec = False
                await self._execute_tool_calls(c, tid, task, result, tool_calls, messages)
                if max_tool_turns >= 4 and tool_turns == max_tool_turns - 2:
                    await self._act(c, tid, "nudge", f"tool-budget warning ({tool_turns}/{max_tool_turns} turns used; 2 left)")
                    messages.append(
                        {
                            "role": "user",
                            "content": AGENT_TOOL_BUDGET_WARNING_TEMPLATE.format(used=tool_turns, limit=max_tool_turns),
                        }
                    )
                continue  # another model turn with tool results folded in

            is_code_task = (task.get("required_agent_type") or "") == "code"
            if has_exec_tool and (wrote_since_exec or (is_code_task and not ran_exec)) and not exec_nudged:
                exec_nudged = True
                nudge = AGENT_EXEC_AFTER_WRITE_NUDGE if wrote_since_exec else AGENT_EXEC_REQUIRED_NUDGE
                await self._act(c, tid, "nudge", "nudging code agent to run execute before finishing")
                messages.append({"role": "assistant", "content": result})
                messages.append({"role": "user", "content": nudge})
                continue

            if has_exec_tool and ran_exec and not fail_nudged and _exec_log_has_failure(self._last_ok_exec_log):
                fail_nudged = True
                await self._act(c, tid, "nudge", "nudging agent to reconcile failing assertion/False in last execute log")
                messages.append({"role": "assistant", "content": result})
                messages.append({"role": "user", "content": AGENT_EXEC_RECONCILE_NUDGE})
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
            if done.startswith("YES") or (from_reasoning and not done.startswith("NO")):
                break
            gate_rejects += 1
            if not ran_inline:
                messages.append({"role": "user", "content": AGENT_CONTINUE_PROMPT})
        result = result or ""
        if tool_turns >= max_tool_turns:
            await self._act(c, tid, "tool", f"hit tool-call cap ({max_tool_turns}); finalizing with what we have", "")
        if self._stop:
            # Shutdown observed: return partial work now; _run_once releases the task.
            return result or ""
        if result.strip():
            # Agent already produced a complete non-tool-call deliverable; skip redundant finalization call.
            return result
        await self._act(c, tid, "llm_start", f"writing final result via {llm_cfg.model} (this call can take minutes)")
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

    async def _run_llm_tool(self, c: EreborClient, tid: int, task: dict, name: str, args: dict) -> str:
        """Execute one LLM-requested tool call; returns a string for the model."""
        if name == "write":
            import hashlib

            w_path = str(args.get("path") or args.get("filename") or "").strip()
            w_content = str(args.get("content") or "")
            w_hash = hashlib.sha256(w_content.encode("utf-8", errors="replace")).hexdigest()[:16]
            w_key = (w_path, w_hash)
            if w_path and w_key in self._seen_writes:
                log.info("task #%s [dup_guard] blocked duplicate write(%s)", tid, w_path)
                return (
                    f"ALREADY WRITTEN ({w_path}): you already wrote these exact file contents in this task. "
                    "Do NOT rewrite the same file again — run `execute` (if available), make a genuine edit, "
                    "or finalize your deliverable now."
                )
            if w_path:
                self._seen_writes.add(w_key)
                # Invalidate cached read guard for this path since its contents changed.
                self._seen_reads = {k for k in self._seen_reads if k[0] != w_path}
        elif name == "read":
            r_path = str(args.get("path") or args.get("filename") or "").strip()
            r_range = f"{args.get('start_line', '')}:{args.get('end_line', '')}:{args.get('max_chars', '')}"
            r_key = (r_path, r_range)
            if r_path and r_key in self._seen_reads:
                log.info("task #%s [dup_guard] blocked duplicate read(%s)", tid, r_path)
                return (
                    f"ALREADY READ ({r_path}): you already read this exact file/range and it has not changed. "
                    "Use the contents already in context and proceed to your next step."
                )
            if r_path:
                self._seen_reads.add(r_key)
        elif name == "execute":
            # Execution may create or modify files in the workdir; clear read cache.
            self._seen_reads.clear()
        if name in ("web_search", "arxiv_search"):
            norm_q = " ".join(str(args.get("query", "")).lower().split())
            if norm_q and (name, norm_q) in self._seen_queries:
                log.info("task #%s [dup_guard] blocked duplicate %s(%s)", tid, name, norm_q[:80])
                return (
                    f"ALREADY SEARCHED ({name}): you already ran this exact query in this task. "
                    "Use `fetch_arxiv` if you need full paper equations/theorems, try a distinct query, "
                    "or synthesize from the results already returned."
                )
            if norm_q:
                self._seen_queries.add((name, norm_q))
        elif name == "fetch_arxiv":
            raw_id = str(args.get("arxiv_id", "")).strip().lower()
            norm_id = re.sub(r"^arxiv:\s*", "", raw_id)
            norm_id = re.sub(r"v\d+$", "", norm_id).strip()
            norm_q = " ".join(str(args.get("query", "")).lower().split())
            key = ("fetch_arxiv", f"{norm_id}|{norm_q}")
            if norm_id and key in self._seen_queries:
                log.info("task #%s [dup_guard] blocked duplicate fetch_arxiv(%s, %s)", tid, norm_id, norm_q[:60])
                return (
                    f"ALREADY FETCHED (fetch_arxiv {norm_id}): you already fetched this paper with this query. "
                    "Use a more specific `query` (e.g. 'Theorem 1') or synthesize from the excerpt already returned."
                )
            if norm_id:
                prior_for_id = sum(
                    1 for tname, qval in self._seen_queries
                    if tname == "fetch_arxiv" and qval.startswith(f"{norm_id}|")
                )
                if prior_for_id >= 3:
                    log.info("task #%s [dup_guard] blocked excess fetch_arxiv(%s) (%d/3)", tid, norm_id, prior_for_id)
                    return (
                        f"FETCH CAP REACHED (fetch_arxiv {norm_id}): you have already fetched {prior_for_id} excerpts "
                        "from this paper in this task. Do not fetch it again — synthesize your answer from the "
                        "excerpts already returned."
                    )
                self._seen_queries.add(key)
        if name == "query_graph":
            norm_q = " ".join(str(args.get("query", "")).lower().split())
            norm_k = str(args.get("kind") or "").strip().lower()
            gkey = ("query_graph", f"{norm_k}|{norm_q}")
            if gkey in self._seen_queries:
                log.info("task #%s [dup_guard] blocked duplicate query_graph(%s, %s)", tid, norm_k, norm_q[:60])
                return (
                    "ALREADY QUERIED (query_graph): you already ran this exact knowledge graph query in this task. "
                    "Use a different `query`/`kind` or synthesize from the canonical entities already returned."
                )
            self._seen_queries.add(gkey)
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
        if name == "search_context":
            norm_q = " ".join(str(args.get("query", "")).lower().split())
            norm_at = str(args.get("agent_type") or "").strip().lower()
            skey = ("search_context", f"{norm_at}|{norm_q}")
            if norm_q and skey in self._seen_queries:
                log.info("task #%s [dup_guard] blocked duplicate search_context(%s)", tid, norm_q[:80])
                return (
                    "ALREADY SEARCHED (search_context): you already ran this exact context search in this task. "
                    "Synthesize from the verified context already returned or proceed with your implementation."
                )
            if norm_q:
                self._seen_queries.add(skey)
            try:
                hits = _loads(
                    await c.tool(
                        "search_context",
                        query=str(args.get("query", "")),
                        k=int(args.get("k") or 4),
                        agent_type=str(args.get("agent_type") or ""),
                    )
                )
                return json.dumps(hits, default=str)[:4000]
            except Exception as exc:  # noqa: BLE001
                return f"ERROR (search_context): {type(exc).__name__}: {exc}"
        from .tools import ToolConfig, ToolContext, run_tool

        tc = self.cfg.tools.get(name) or ToolConfig(name=name)
        ctx = ToolContext(
            agent_type=task.get("required_agent_type"),
            workdir=self._current_workdir or self.workdir,
            parent_workdirs=self._current_parent_workdirs,
            runner=self.podman,
        )
        try:
            out = await asyncio.to_thread(run_tool, tc, ctx, args)
        except Exception as exc:  # noqa: BLE001
            return f"ERROR ({name}): {type(exc).__name__}: {exc}"
        if name == "execute":
            # Persist ground-truth Podman execution log so the orchestrator verifier can audit
            # real container exit codes / stdout rather than trusting self-reported prose.
            # Keep the last substantive successful run alongside a trailing failed/trivial check
            # so a late `ls`/`pip` call cannot overwrite the real benchmark output.
            code_src = str(args.get("code", ""))
            if code_src.strip():
                await self._save(c, tid, "last_execute.py", code_src, "code")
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
            except BaseException as exc:  # noqa: BLE001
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
            )

    def _merge_daemon_podman(self, daemon_podman: dict | None) -> None:
        """Inherit [podman] images/run_flags/timeout from the daemon (erebor.toml), with local agent.toml taking precedence."""
        if not isinstance(daemon_podman, dict):
            return
        d_images = daemon_podman.get("images") or {}
        d_flags = daemon_podman.get("run_flags") or []
        d_timeout = int(daemon_podman.get("timeout") or 120)
        merged_images = {**d_images, **(self.cfg.podman.images or {})}
        merged_flags = list(self.cfg.podman.run_flags) if self.cfg.podman.run_flags else list(d_flags)
        merged_timeout = self.cfg.podman.timeout if self.cfg.podman.timeout != 120 else d_timeout
        if (
            merged_images != self.cfg.podman.images
            or merged_flags != self.cfg.podman.run_flags
            or merged_timeout != self.cfg.podman.timeout
        ):
            self.cfg.podman = PodmanConfig(images=merged_images, run_flags=merged_flags, timeout=merged_timeout)
            self.podman = PodmanRunner(self.cfg.podman)

    async def run_forever(self) -> None:
        self._install_signal_handlers()
        self._ping_llm()
        async with EreborClient(self.url).connect() as c:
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
                for m, rates in reg["pricing"].items():
                    if isinstance(rates, dict) and m not in self.budget.pricing:
                        self.budget.pricing[str(m)] = (float(rates.get("input", 0.0)), float(rates.get("output", 0.0)))
            if reg and reg.get("agent_types"):
                self._merge_daemon_agent_types(reg["agent_types"])
            console(
                f"erebor-agent {self.name}: connected to daemon at {self.url} "
                f"[uid={self.agent_uid[:8]} id={self._agent_id} workdir={self.workdir}]"
            )
            log.info("agent %s connected to daemon at %s", self.name, self.url)
            while not self._stop:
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