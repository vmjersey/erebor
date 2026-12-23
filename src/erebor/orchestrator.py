"""Orchestrator: an MCP client process that continuously vets, verifies, and creates work.

It only manages the queue. It reacts to `proposed` and `completed` tasks, checks for
duplication via the vector store, handles failures, decides when the run is finished, and
publishes the final report. Agents are launched independently via `erebor agent`.
"""
from __future__ import annotations

import asyncio
import inspect
import json
import os
import re
import socket
import time
from typing import Any, Callable

from .client import EreborClient, UsageReporter, _loads, load_or_create_uid, normalize_workdir
from .config import (
    DEFAULT_DIFFICULTY,
    TASK_DIFFICULTIES,
    AgentType,
    BudgetConfig,
    EreborConfig,
    LLMConfig,
    OrchestratorConfig,
    escalate_difficulty,
    max_difficulty,
    normalize_difficulty,
)
from .decomposition import (
    ALLOWED_AGENT_TYPES,
    extract_refs,
    map_agent_type,
    needs_code_execution,
    parse_decomposition,
    rewrite_batch_refs,
    strip_think_tags,
    unpack_item,
)
from .llm import Budget, LLMClient
from .logging import console, get_logger
from .prompts import (
    APPROVE_SYSTEM,
    DECIDE_COMPLETE_SYSTEM,
    DECOMPOSE_SYSTEM,
    EXPAND_SYSTEM,
    REPORT_INTRO_SYSTEM,
    REWRITE_SYSTEM,
    VERIFY_SYSTEM,
    resolve_orchestrator_prompt,
)
from .store.db import TaskStore

log = get_logger()

# Only re-print the (unchanged) per-tick status line at most this often; it is otherwise
# printed only when the queue-state summary actually changes, so the console/log isn't a
# one-line-per-second wall.
_LIVENESS_SECONDS = 30.0


class Orchestrator:
    def __init__(
        self,
        cfg: OrchestratorConfig | EreborConfig,
        agent_types: list[AgentType] | None = None,
        poll_interval: float | None = None,
        max_concurrent_judgements: int | None = None,
        reset_running: bool = False,
    ) -> None:
        self.cfg = cfg
        self.reset_running = bool(reset_running)
        self.agent_types = agent_types or []
        ep = getattr(cfg, "daemon_endpoint", "") or ""
        self.url = ep if ep else f"http://{cfg.mcp.host}:{cfg.mcp.port}/mcp"
        self.api_key = str(
            getattr(cfg, "daemon_api_key", "") or getattr(getattr(cfg, "mcp", None), "api_key", "") or ""
        ).strip()
        self.poll = float(poll_interval if poll_interval is not None else getattr(cfg, "poll_interval", 1.0))
        conc = max_concurrent_judgements if max_concurrent_judgements is not None else getattr(cfg, "max_concurrent_judgements", 4)
        self.max_concurrent_judgements = max(1, int(conc))
        self._judge_sem = asyncio.Semaphore(self.max_concurrent_judgements)
        caps = getattr(cfg, "budget", None) or BudgetConfig()
        self.budget = Budget(caps=caps, pricing=cfg.pricing)
        self.usage = UsageReporter(self.url, api_key=self.api_key)
        self.budget.on_record = self.usage.push
        self.llm = LLMClient(cfg.llm, self.budget) if (cfg.llm.api_key or "").strip() else None
        v_cfg = getattr(cfg, "verifier_llm", None)
        self.verifier_llm = (
            LLMClient(v_cfg, self.budget) if (v_cfg is not None and (v_cfg.api_key or "").strip()) else None
        )
        p_cfg = getattr(cfg, "planner_llm", None)
        self.planner_llm = (
            LLMClient(p_cfg, self.budget) if (p_cfg is not None and (p_cfg.api_key or "").strip()) else None
        )
        self._stop = False
        self._seen_completed: set[int] = set()
        self._seen_proposed: set[int] = set()
        self._given_up: set[int] = set()
        self._rewriting_tasks: set[int] = set()
        self._in_flight_verifications: dict[int, asyncio.Task[None]] = {}
        self._decomposed_question = ""
        self.question = ""
        self._steering_direction = ""
        self._warned_no_agents = False
        self._completion_asked = False
        self._expansion_stopped = False
        self._last_early_stop_verified = 0
        self._cross_pollination_interval = max(0, int(getattr(cfg, "cross_pollination_interval", 25) or 25))
        self._last_cross_pollination_verified = 0
        self._last_tick = ""
        self._last_tick_ts = 0.0
        self._announced_question = ""
        self._warned_skip = False
        self._paused = False
        self._last_reclaim_ts = 0.0
        self.workdir = normalize_workdir()
        self.agent_uid = self._load_or_create_identity()
        # Validate any skills/<name>/SKILL.md frontmatter immediately on orchestrator startup.
        from .skills import discover_skills

        skills_cfg = getattr(cfg, "skills", None)
        discover_skills(
            skills_dir=getattr(skills_cfg, "dir", None) if skills_cfg is not None else None,
            base_dir=getattr(cfg, "config_dir", "") or self.workdir,
        )

    def _load_or_create_identity(self) -> str:
        """Persist a UUID in the run directory so the orchestrator keeps the same agent id
        (and daemon row) across restarts."""
        return load_or_create_uid(self.workdir, ".erebor_orchestrator_id")

    def stop(self) -> None:
        self._stop = True
        self.usage.stop()

    # ------------------------------------------------ judging helpers
    def _prompt(self, name: str) -> str:
        """Resolve an orchestrator prompt (checks `prompts/orchestrator_<name>.md` before built-in default)."""
        return resolve_orchestrator_prompt(
            name,
            prompts_cfg=getattr(self.cfg, "prompts", None),
            base_dir=getattr(self.cfg, "config_dir", "") or self.workdir,
        )

    async def _judge_chat(
        self,
        system: str,
        user: str,
        *,
        llm: Any = None,
        timeout: float | None = None,
    ) -> str:
        """Run a system+user chat completion under the orchestrator's concurrency semaphore."""
        client = llm or self.llm
        assert client is not None
        kw: dict[str, Any] = {}
        if timeout is not None:
            try:
                if "timeout" in inspect.signature(self._judge).parameters:
                    kw["timeout"] = timeout
            except (TypeError, ValueError):
                pass
        return await self._judge(
            lambda: client.chat(
                [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ]
            ),
            **kw,
        )

    def _configured_agent_types(self) -> list[Any]:
        return list(getattr(self.cfg, "agent_types", None) or self.agent_types or [])

    def _max_requeues(self) -> int:
        val = self.cfg.max_requeues
        return 3 if val is None else int(val)

    def _next_difficulty(self, current: str | None) -> str:
        """Return escalated difficulty if escalate_on_requeue is enabled, else keep current."""
        if getattr(self.cfg, "escalate_on_requeue", True):
            return escalate_difficulty(current)
        return normalize_difficulty(current)

    async def _hb(self, c: EreborClient, status: str, message: str, detail: str = "") -> None:
        """Report orchestrator liveness + current action (best-effort)."""
        try:
            await c.tool("orchestrator_heartbeat", uid=self.agent_uid, status=status, message=message, detail=detail)
        except Exception:  # noqa: BLE001
            pass

    async def _act(self, c: EreborClient, task_id: int, stage: str, message: str, detail: str = "") -> None:
        """Record an orchestrator action on the task's live activity timeline."""
        try:
            await c.tool("report_activity", task_id=task_id, stage=stage, message=message, detail=detail)
        except Exception:  # noqa: BLE001
            pass

    async def _full(self, c: EreborClient, task_id: int) -> dict:
        """Fetch a single task's FULL payload from the daemon.

        `erebor://tasks` now ships a lean view (no `result`/`resume_context` bodies, capped
        descriptions) so a large queue stays under the MCP SSE size limit. Anywhere the
        orchestrator needs a task's full description/result (vet, verify, follow-up seeding,
        expansion, rewrite, report) it fetches the detail on demand via this helper.
        """
        info = _loads(await c.tool("get_task_detail", task_id=task_id)) or {}
        task = info.get("task") or {}
        if task and info.get("execution_log"):
            task["execution_log"] = info["execution_log"]
        return task

    def _verifier_llm_cfg(self) -> LLMConfig:
        return getattr(self.cfg, "verifier_llm", None) or self.cfg.llm

    def _planner_llm_cfg(self) -> LLMConfig:
        return getattr(self.cfg, "planner_llm", None) or self.cfg.llm

    async def _judge_for(self, llm_cfg: LLMConfig, fn: Callable[[], Any]) -> Any:
        kw: dict[str, Any] = {}
        try:
            if "timeout" in inspect.signature(self._judge).parameters:
                kw["timeout"] = self._judge_timeout(llm_cfg)
        except (TypeError, ValueError):
            pass
        return await self._judge(fn, **kw)

    def _judge_timeout(self, llm_cfg: LLMConfig | None = None) -> float:
        """Hard deadline for a single orchestrator LLM judgement call.

        Respects `[llm].timeout` (or `[verifier.llm].timeout` for verification) from
        `orchestrator.toml` (falling back to 300s if unset/non-positive).
        """
        cfg_obj = llm_cfg or self.cfg.llm
        configured = float(getattr(cfg_obj, "timeout", 0.0) or 0.0)
        return configured if configured > 0 else 300.0

    async def _judge(self, fn: Callable[[], Any], *, timeout: float | None = None) -> Any:
        """Run a sync LLM judgement `fn` on a worker thread under a hard deadline and concurrency cap.

        The OpenAI client, Budget counters, and UsageReporter are all safe to touch from worker
        threads, so this bounds both concurrency and wall-clock time; a hang raises
        asyncio.TimeoutError for the caller to handle.
        """
        deadline = timeout if timeout is not None else self._judge_timeout()
        async with self._judge_sem:
            return await asyncio.wait_for(asyncio.to_thread(fn), timeout=deadline)

    async def _approve(
        self,
        task: dict,
        existing_titles: list[str] | set[str] | None = None,
        prior_hits: list[dict] | None = None,
    ) -> bool:
        """Vet a proposed task; returns True to queue it, False to reject."""
        if not task.get("description") or len(str(task["description"]).strip()) < 10:
            return False
        norm_title = str(task.get("title") or "").strip().lower()
        if norm_title and existing_titles:
            if any(norm_title == str(t).strip().lower() for t in existing_titles):
                return False
        if self.llm:
            llm = self.llm
            parts = []
            if self.question:
                parts.append(f"Research question: {self.question}")
            if existing_titles:
                shown_titles = ", ".join(list(existing_titles)[:30])
                parts.append(f"Existing plan tasks (reject duplicates): {shown_titles}")
            if prior_hits:
                snippets = "; ".join(str(h.get("text") or "")[:150] for h in prior_hits[:3] if h.get("text"))
                if snippets:
                    parts.append(f"Prior related findings: {snippets}")
            parts.append(f"Proposed sub-task title: {task.get('title') or ''}")
            parts.append(f"Proposed sub-task description:\n{task['description']}")
            prompt = "Does this sub-task fit a coherent research plan without duplicating existing work?\n\n" + "\n".join(parts)
            answer = await self._judge_chat(self._prompt("approve"), prompt)
            return answer.strip().upper().startswith("APPROVE")
        return True

    @staticmethod
    def _parse_verdict(answer: str) -> tuple[str, str]:
        """Parse a judge reply like 'INCOMPLETE: reason' into a (verdict, reason) pair.

        The verdict token is the first word (case-insensitive); everything after the
        colon is the human-readable reason (used to explain why to the next agent).
        Also handles `<think>...</think>` blocks or markdown formatting around the token.
        """
        raw = strip_think_tags(answer).strip()
        if not raw:
            return ("", "")
        lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
        candidates = [lines[0]] + list(reversed(lines[1:]))
        for ln in candidates:
            cleaned = re.sub(r"^[\*\_`#\-\s]+", "", ln)
            cleaned = re.sub(r"^(?:verdict|decision)\s*:\s*", "", cleaned, flags=re.IGNORECASE)
            verdict_tok = cleaned.split(":", 1)[0].strip().strip("*_`").upper()
            reason = cleaned.split(":", 1)[1].strip() if ":" in cleaned else ""
            if verdict_tok.startswith("INCOMPLETE"):
                return ("newtask", reason or "result incomplete; a follow-up task is needed")
            if verdict_tok.startswith("INCORRECT"):
                return ("requeue", reason or "result incorrect; requeue with clarified description")
            if verdict_tok.startswith("VERIFIED"):
                return ("verified", reason or "ok")
        return ("", raw)

    @staticmethod
    def _result_snippet(result: str, limit: int = 16000, tail_ratio: float = 0.25) -> str:
        """Return `result` for the judge, keeping both the head and the tail so a long
        answer's closing/main block (which is exactly what's most often on the line) is
        never cut off. Blindly taking the first N chars hides the end of long results and
        caused complete answers to be misjudged as incomplete/truncated."""
        result = result or ""
        if len(result) <= limit:
            return result
        tail = max(int(limit * tail_ratio), 1)
        return result[: limit - tail] + "\n......[truncated; see tail below]......\n" + result[-tail:]

    async def _kg_context_for(self, c: EreborClient, query: str = "", limit: int = 12) -> str:
        """Fetch a compact canonical Knowledge Graph summary from the daemon (best-effort)."""
        from .store.kg import format_kg_payload

        try:
            data = _loads(await c.tool("query_graph", query=(query or "")[:120], limit=limit)) or {}
            if not (data.get("nodes") or []) and query:
                data = _loads(await c.tool("query_graph", query="", limit=limit)) or {}
        except Exception:  # noqa: BLE001 - KG lookup must never block orchestration
            return ""
        return format_kg_payload(data, compact=True, max_chars=1800, max_edges_per_node=3, limit=limit)

    def _direction_block(self) -> str:
        """Format the active human steering direction (if any) for orchestrator prompts."""
        d = (self._steering_direction or "").strip()
        if not d:
            return ""
        return f"\n\nHUMAN STEERING DIRECTION (follow and prioritize this guidance):\n{d}"

    async def _verify(self, task: dict, kg_context: str = "") -> tuple[str, str]:
        """Judge a completed task. Returns (verdict, message) where verdict in verified|requeue|newtask."""
        result = task.get("result") or ""
        if len(result.strip()) < 20:
            return ("requeue", "result is empty/too short; requeue")
        llm = self.verifier_llm or self.llm
        if not llm:
            return ("verified", "ok")
        shown = self._result_snippet(result, 8000)
        atype = task.get("required_agent_type") or "research"
        attempt = int(task.get("requeue_count", 0) or 0) + 1
        exec_block = ""
        if task.get("execution_log"):
            exec_block = (
                "\n\nGROUND-TRUTH PODMAN EXECUTION LOG (recorded by daemon from container):\n"
                f"{self._result_snippet(str(task['execution_log']), 6000, tail_ratio=0.5)}"
            )
        elif atype == "code":
            exec_block = (
                "\n\nGROUND-TRUTH PODMAN EXECUTION LOG: (none recorded — the agent did NOT call "
                "`execute` in Podman; reject as INCORRECT if the task required running code)"
            )
        kg_block = ""
        if kg_context:
            kg_block = (
                "\n\nCANONICAL KNOWLEDGE GRAPH (verified prior symbols, theorems & assumptions — "
                "flag contradictions or notation drift):\n"
                f"{kg_context}"
            )
        v_timeout = self._judge_timeout(self._verifier_llm_cfg())
        judge_kw: dict[str, Any] = {}
        try:
            if "timeout" in inspect.signature(self._judge).parameters:
                judge_kw["timeout"] = v_timeout
        except (TypeError, ValueError):
            pass
        answer = ""
        for _ in range(2):
            try:
                answer = await self._judge(
                    lambda: llm.chat(
                        [
                            {"role": "system", "content": self._prompt("verify")},
                            {
                                "role": "user",
                                "content": (
                                    f"AGENT TYPE: {atype} (attempt #{attempt})\n"
                                    f"DESCRIPTION:\n{task['description']}\n\n"
                                    f"RESULT:\n{shown}{exec_block}{kg_block}{self._direction_block()}"
                                ),
                            },
                        ]
                    ),
                    **judge_kw,
                )
            except asyncio.TimeoutError:
                # A hung judge (slow/degraded endpoint) must not wedge the loop: retry via the
                # normal requeue path so a persistent failure eventually hits max_requeues.
                return ("requeue", f"verification timed out after {v_timeout:.0f}s; retry")
            verdict, reason = self._parse_verdict(answer)
            if verdict:
                return (verdict, reason)
        # Empty or unparseable judge output is a transient judge failure, not an agent failure:
        # raise so _verify_completed_tasks leaves the task in `completed` and retries next tick.
        raise RuntimeError(f"unparseable judge output: {(answer or '<empty>')[:120]}")

    def _log_tick_summary(self, run: dict, tasks: list) -> None:
        counts: dict[str, int] = {}
        for t in tasks:
            counts[t["state"]] = counts.get(t["state"], 0) + 1
        # Only reprint the tick summary when it changed or ~30s has passed (liveness), so the
        # console/log doesn't become one identical line per second.
        summary = f"run={run.get('status')!r} tasks={ {k: counts[k] for k in sorted(counts)} or 0 }"
        now = time.time()
        if summary != self._last_tick or now - self._last_tick_ts >= _LIVENESS_SECONDS:
            console(f"tick: {summary}")
            self._last_tick = summary
            self._last_tick_ts = now
        # Announce the research question once, only when it changes (never on every tick).
        if self.question and self.question != self._announced_question:
            console(f"research question: {self.question}")
            self._announced_question = self.question

    async def _check_stop_or_budget(self, c: EreborClient, run: dict) -> bool:
        if run.get("status") in ("answered", "ended", "budget_exhausted"):
            self._paused = False
            console(f"run is {run.get('status')!r}; orchestrator winding down")
            log.info("run is %s; orchestrator winding down", run.get("status"))
            self._stop = True
            return True
        exhausted = self.budget.exhausted()
        if not exhausted:
            try:
                usage = _loads(await c.resource("erebor://usage")) or {}
            except Exception:  # noqa: BLE001
                usage = {}
            if usage.get("exhausted"):
                exhausted = "budget_exhausted"
            else:
                max_tok = int(usage.get("max_tokens") or self.budget.caps.max_tokens or 0)
                max_money = float(usage.get("max_money") or self.budget.caps.max_money or 0.0)
                tot_tok = int(usage.get("tokens_in", 0) or 0) + int(usage.get("tokens_out", 0) or 0)
                tot_cost = float(usage.get("cost", 0.0) or 0.0)
                if (max_tok and tot_tok >= max_tok) or (max_money and tot_cost >= max_money):
                    exhausted = "budget_exhausted"
        if exhausted:
            await c.tool("end_erebor", reason=exhausted)
            return True
        return False

    @staticmethod
    async def _call_compat(fn: Callable[..., Any], *args: Any) -> Any:
        """Invoke `fn(*args)`, trimming trailing optional args if `fn` is a narrower test stub."""
        try:
            params = list(inspect.signature(fn).parameters.values())
            has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params)
            if not has_varargs:
                pos_count = sum(
                    1 for p in params
                    if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
                )
                args = args[:pos_count]
        except (TypeError, ValueError):
            pass
        res = fn(*args)
        if inspect.isawaitable(res):
            res = await res
        return res

    async def _vet_proposed_tasks(self, c: EreborClient, tasks: list) -> None:
        existing_titles: list[str] = [
            str(t.get("title") or "")
            for t in tasks
            if t.get("state") not in ("proposed", "removed") and t.get("title")
        ]
        pending = [t for t in tasks if t["state"] == "proposed" and t["id"] not in self._seen_proposed]
        for t in pending:
            try:
                tf = await self._full(c, t["id"]) or t
                prior_hits: list[dict] = []
                if self.llm and tf.get("description"):
                    try:
                        prior_hits = _loads(await c.tool("search_context", query=str(tf["description"])[:500], k=3)) or []
                    except Exception:  # noqa: BLE001
                        prior_hits = []
                approve = await self._call_compat(self._approve, tf, list(existing_titles), prior_hits)
            except Exception as exc:  # noqa: BLE001
                console(f"vet #{t['id']}: error {type(exc).__name__}: {exc} (retrying next tick)")
                continue
            self._seen_proposed.add(t["id"])  # only mark handled after success
            if approve:
                existing_titles.append(str(t.get("title") or ""))
                await c.tool("approve_task", task_id=t["id"])
                await self._act(c, t["id"], "vet", "approved by orchestrator", t["title"])
                console(f"vet: approved #{t['id']} '{t['title']}'")
                log.info("approved task %s", t["id"])
            else:
                await c.tool("reject_task", task_id=t["id"])
                await self._act(c, t["id"], "vet", "rejected by orchestrator", t["title"])
                console(f"vet: rejected #{t['id']} '{t['title']}'")
                log.info("rejected task %s", t["id"])

    def _reap_finished_verifications(self) -> None:
        """Drop finished background verification tasks from `_in_flight_verifications`."""
        done_ids = [tid for tid, fut in self._in_flight_verifications.items() if fut.done()]
        for tid in done_ids:
            fut = self._in_flight_verifications.pop(tid, None)
            if fut is not None and not fut.cancelled():
                exc = fut.exception()
                if exc is not None:
                    log.warning("background verify task #%s raised unexpectedly: %s", tid, exc)

    async def _cancel_in_flight_verifications(self) -> None:
        """Cancel and await any background verification tasks on shutdown."""
        tasks = list(self._in_flight_verifications.values())
        self._in_flight_verifications.clear()
        for fut in tasks:
            fut.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    async def _verify_one_task(self, c: EreborClient, t: dict) -> None:
        """Fetch full context, verify one completed task, and immediately apply its verdict."""
        tid = t["id"]
        try:
            tf = await self._full(c, tid) or t  # lean list -> full result/description for judging
            kg_ctx = await self._kg_context_for(c, query=tf.get("title") or "", limit=10)
            await self._hb(c, "verifying", f"verifying task #{tf['id']}", tf["title"])
            v_cfg = self._verifier_llm_cfg()
            await self._act(
                c,
                tf["id"],
                "verify_start",
                f"verifying via {v_cfg.model} (timeout {self._judge_timeout(v_cfg):.0f}s; can take minutes)",
            )
            t0 = time.time()
            try:
                res = await self._call_compat(self._verify, tf, kg_ctx)
            except Exception as exc:  # noqa: BLE001
                console(f"verify #{tf['id']}: error {type(exc).__name__}: {exc} (retrying next tick)")
                await self._hb(c, "error", f"verify error on task #{tf['id']}: {type(exc).__name__}", str(exc)[:200])
                log.warning("verify error on task %s: %s (will retry)", tf["id"], exc)
                return
            elapsed = time.time() - t0
            verdict, note = res
            await self._act(
                c,
                tf["id"],
                "verify_done",
                f"judged {verdict} in {elapsed:.1f}s: {note[:180]}",
            )
            console(f"verify #{tf['id']}: {verdict} ({note})")
            self._seen_completed.add(tid)  # only mark handled after a successful judgement
            await self._apply_verification_verdict(c, tf, verdict, note)
        finally:
            self._in_flight_verifications.pop(tid, None)

    async def _verify_completed_tasks(
        self, c: EreborClient, tasks: list, *, background: bool = False
    ) -> None:
        self._reap_finished_verifications()
        candidates = [
            t
            for t in tasks
            if t["state"] == "completed"
            and t["id"] not in self._seen_completed
            and t["id"] not in self._in_flight_verifications
        ]
        if not candidates:
            return
        spawned: list[asyncio.Task[None]] = []
        for t in candidates:
            tid = t["id"]
            fut = asyncio.create_task(self._verify_one_task(c, t), name=f"verify-task-{tid}")
            self._in_flight_verifications[tid] = fut
            spawned.append(fut)
        if not background:
            await asyncio.gather(*spawned, return_exceptions=True)
            self._reap_finished_verifications()

    async def _apply_verification_verdict(self, c: EreborClient, t: dict, verdict: str, note: str) -> None:
        if verdict == "verified":
            await c.tool("verify_task", task_id=t["id"])
            await c.tool("add_verdict", task_id=t["id"], decision="verified", note=note)
            await self._act(c, t["id"], "verify", "verified by orchestrator", note)
            log.info("verified task %s (%s)", t["id"], note)
            return
        n = int(t.get("requeue_count", 0) or 0)
        max_requeues = self._max_requeues()
        if max_requeues and n >= max_requeues:
            # Mark given_up synchronously BEFORE fail_task so the main poll loop's
            # _handle_failed_tasks() cannot race and spawn a duplicate rewrite wave.
            self._given_up.add(t["id"])
            await c.tool("fail_task", task_id=t["id"])
            await c.tool("add_verdict", task_id=t["id"], decision="failed", note=f"failed verification {n + 1} times (max {max_requeues} requeues); gave up: {note}")
            await self._act(c, t["id"], "verify", f"gave up after {n} requeues (max {max_requeues}); replacing task", note)
            log.warning("gave up on task %s after %s requeues (max %s); replacing", t["id"], n, max_requeues)
            await self._replace_failed_task(c, t)
            return
        next_diff = self._next_difficulty(t.get("difficulty"))
        await c.tool(
            "requeue_task",
            task_id=t["id"],
            clear_result=True,
            new_description=self._clarified(t, note, verdict=verdict),
            seed_resume=(verdict == "newtask"),
            difficulty=next_diff,
        )
        self._seen_completed.discard(t["id"])  # it will be re-verified when completed again
        await c.tool("add_verdict", task_id=t["id"], decision="requeued", note=note)
        esc_msg = f" (difficulty -> {next_diff})" if next_diff != normalize_difficulty(t.get("difficulty")) else ""
        await self._act(c, t["id"], "verify", f"requeued by orchestrator (verification failure {n + 1}){esc_msg}", note)
        log.warning("requeued task %s%s (%s)", t["id"], esc_msg, note)

    async def _handle_failed_tasks(self, c: EreborClient, tasks: list) -> None:
        for t in tasks:
            if t["state"] == "failed":
                if t["id"] in self._given_up:
                    continue
                if t.get("unsatisfiable"):
                    # Blocked by permanently dead parent(s); retrying cannot succeed.
                    self._given_up.add(t["id"])
                    continue
                n = int(t.get("requeue_count", 0) or 0)
                max_requeues = self._max_requeues()
                if t.get("followups"):
                    # A superseded original (already replaced by follow-up/rewrite sub-tasks):
                    # the replacements carry the work, so never requeue the dead original.
                    continue
                if max_requeues and n >= max_requeues:
                    self._given_up.add(t["id"])
                    await self._act(c, t["id"], "verify", f"gave up on failed task #{t['id']} after {n} requeues (max {max_requeues})")
                    await c.tool("add_verdict", task_id=t["id"], decision="failed", note=f"task failed after being requeued {n} times (max {max_requeues}); gave up")
                    console(f"failure handled: gave up on #{t['id']} after {n} requeues (max {max_requeues})")
                    log.warning("gave up on failed task %s after %s requeues (max %s)", t["id"], n, max_requeues)
                    await self._replace_failed_task(c, t)
                else:
                    next_diff = self._next_difficulty(t.get("difficulty"))
                    await c.tool("requeue_task", task_id=t["id"], clear_result=True, difficulty=next_diff)
                    await c.tool("add_verdict", task_id=t["id"], decision="failed", note="task failed; requeued by orchestrator")
                    await self._act(c, t["id"], "verify", f"requeued failed task by orchestrator (difficulty -> {next_diff})")
                    console(f"failure handled: requeued #{t['id']} (difficulty={next_diff})")
                    log.warning("requeued failed task %s (difficulty=%s)", t["id"], next_diff)

    @staticmethod
    def _effectively_done(t: dict) -> bool:
        if t["state"] in ("verified", "removed", "failed"):
            return True
        if t["state"] == "queued" and t.get("unsatisfiable"):
            return True
        return False

    async def _findings_digest(self, c: EreborClient, tasks: list, max_chars: int = 12000) -> tuple[list[dict], str]:
        """Fetch full details for all `verified` tasks and build a bounded text digest."""
        verified = sorted(
            [t for t in tasks if t["state"] == "verified"],
            key=lambda x: int(x.get("priority") or 0),
            reverse=True,
        )
        detailed: list[dict] = []
        blocks: list[str] = []
        used = 0
        for t in verified:
            tf = await self._full(c, t["id"]) or t
            detailed.append(tf)
            snippet = self._result_snippet(tf.get("result") or "", limit=1500)
            entry = f"### {tf.get('title') or ''}\n{snippet}"
            if used + len(entry) <= max_chars:
                blocks.append(entry)
                used += len(entry)
        return detailed, "\n\n".join(blocks)

    async def _check_completion(self, c: EreborClient, run: dict, tasks: list) -> None:
        if self._in_flight_verifications:
            return
        terminal = bool(tasks) and all(self._effectively_done(t) for t in tasks)
        states = {t["state"] for t in tasks}
        if not terminal:
            self._completion_asked = False  # new active work appeared; a later terminal phase re-consults
            return
        if run.get("status") != "running":
            return
        if int(run.get("expand_request") or 0) > 0:
            return
        if self._completion_asked or run.get("awaiting_steering"):
            return  # waiting for human steering (generate N tasks or publish report)
        evidence = await self._completion_evidence(c, tasks)
        done = await self._call_compat(self._decide_complete, evidence)
        self._completion_asked = True
        console(f"all active tasks are done ({sorted(states)}); completion decision: {'done' if done else 'awaiting human steering'}")
        log.info("completion decision for run: %s", "done" if done else "more-work-needed; awaiting human steering")
        if done:
            report = await self._build_report(c, tasks)
            await c.tool("publish_report", markdown=report)
            for t in tasks:
                if t["state"] == "verified":
                    await self._act(c, t["id"], "report", "contributed to final report (orchestrator)")
            await self._hb(c, "publishing", "final report published")
            console("final report published")
            log.info("published final report")
        else:
            try:
                await c.tool("set_run_steering", awaiting_steering=True)
            except Exception:  # noqa: BLE001
                pass
            await self._hb(c, "steering", "awaiting human steering (generate more tasks or publish report)")

    async def _check_agent_availability(self, c: EreborClient, tasks: list) -> None:
        agents = _loads(await c.resource("erebor://agents")) or []
        runnable = [t["id"] for t in tasks if t["state"] in ("queued", "running")]
        if runnable and not agents:
            if not self._warned_no_agents:
                self._warned_no_agents = True
                console(
                    f"queue has unclaimed work (#{runnable}) but no agents are registered — "
                    f"start one with `erebor agent --config agent.toml`"
                )
        elif agents:
            self._warned_no_agents = False

    async def _reclaim_expired_leases(self, c: EreborClient, tasks: list) -> None:
        """Periodically reclaim `running` tasks whose worker leases have lapsed (both running & paused)."""
        if not any(t.get("state") == "running" for t in tasks):
            return
        now = time.time()
        if now - getattr(self, "_last_reclaim_ts", 0.0) < 15.0:
            return
        self._last_reclaim_ts = now
        try:
            res = _loads(await c.tool("requeue_running_tasks", force=False)) or {}
            count = int(res.get("count") or 0)
            if count:
                console(f"reclaimed {count} expired-lease running task(s) back to queued")
                log.info("reclaimed %s expired-lease running task(s) back to queued", count)
        except Exception as exc:  # noqa: BLE001
            log.debug("expired-lease reclaim skipped: %s", exc)

    async def _build_swarm_status_snapshot(self, c: EreborClient, run: dict, tasks: list) -> str:
        """Build a concise, factual snapshot of the current swarm state for human Q&A / direction."""
        by_state: dict[str, int] = {}
        by_diff: dict[str, int] = {}
        for t in tasks:
            st = str(t.get("state") or "unknown")
            by_state[st] = by_state.get(st, 0) + 1
            if st != "removed":
                d = normalize_difficulty(t.get("difficulty"))
                by_diff[d] = by_diff.get(d, 0) + 1
        lines = [
            f"Research Question: {run.get('question') or self.question or '(none)'}",
            f"Run Status: {run.get('status') or 'unknown'} (awaiting_steering={bool(run.get('awaiting_steering'))})",
            f"Active Steering Direction: {self._steering_direction or '(none)'}",
            f"Total Tasks: {len(tasks)} | By State: {by_state} | By Difficulty (non-removed): {by_diff}",
        ]
        try:
            usage = _loads(await c.resource("erebor://usage")) or {}
            lines.append(
                f"Usage: tokens_in={int(usage.get('tokens_in') or 0):,}, "
                f"tokens_out={int(usage.get('tokens_out') or 0):,}, "
                f"cost=${float(usage.get('cost') or 0.0):.4f}"
            )
        except Exception:  # noqa: BLE001
            pass
        try:
            agents = _loads(await c.resource("erebor://agents")) or []
            workers = [a for a in agents if a.get("agent_type") != "orchestrator"]
            working = sum(1 for a in workers if a.get("status") == "working")
            lines.append(f"Workers: {len(workers)} registered ({working} working, {len(workers) - working} idle)")
        except Exception:  # noqa: BLE001
            pass
        running = [t for t in tasks if t.get("state") == "running"][:8]
        if running:
            lines.append("Currently Running: " + "; ".join(f"#{t['id']} [{t.get('required_agent_type')}/{t.get('difficulty')}] {t.get('title')}" for t in running))
        completed = [t for t in tasks if t.get("state") == "completed"][:8]
        if completed:
            lines.append("Awaiting Verification: " + "; ".join(f"#{t['id']} {t.get('title')}" for t in completed))
        recent_verified = sorted([t for t in tasks if t.get("state") == "verified"], key=lambda x: int(x.get("id") or 0), reverse=True)[:12]
        if recent_verified:
            lines.append("Recent Verified Tasks: " + "; ".join(f"#{t['id']} [{t.get('required_agent_type')}] {t.get('title')}" for t in recent_verified))
        recent_failed = sorted([t for t in tasks if t.get("state") == "failed"], key=lambda x: int(x.get("id") or 0), reverse=True)[:8]
        if recent_failed:
            lines.append("Recent Failed Tasks: " + "; ".join(f"#{t['id']} (requeues={t.get('requeue_count', 0)}) {t.get('title')}" for t in recent_failed))
        kg_ctx = await self._kg_context_for(c, query="", limit=12)
        if kg_ctx:
            lines.append(f"Knowledge Graph Snapshot:\n{kg_ctx}")
        roles_block = self._configured_roles_block()
        if roles_block:
            lines.append(roles_block)
        return "\n".join(lines)

    async def _handle_orchestrator_messages(self, c: EreborClient, run: dict, tasks: list) -> None:
        """Process pending human Q&A messages and direction-spawn requests from the `/orchestrator` tab."""
        try:
            pending = _loads(await c.tool("get_pending_orchestrator_messages", limit=5)) or []
        except Exception:  # noqa: BLE001
            return
        if not isinstance(pending, list) or not pending:
            return
        snapshot = await self._build_swarm_status_snapshot(c, run, tasks)
        for msg in pending:
            mid = msg.get("id")
            if mid is None:
                continue
            kind = str(msg.get("kind") or "question").strip().lower()
            prompt = str(msg.get("prompt") or "").strip()
            req_count = max(0, min(100, int(msg.get("requested_count") or 0)))
            await self._hb(c, "answering", f"handling human {kind} #{mid}", prompt[:120])
            created_ids: list[int] = []
            try:
                if not self.llm:
                    reply = f"(No orchestrator LLM configured)\n\n{snapshot}"
                elif kind == "direction":
                    target_n = req_count if req_count > 0 else 6
                    count_clause = (
                        f"EXACTLY {target_n} distinct pipe-delimited tasks"
                        if req_count > 0
                        else "1 to 6 pipe-delimited tasks"
                    )
                    sys_prompt = (
                        "You are the Erebor Research Orchestrator. The human operator has provided a new "
                        "steering direction and requested concrete new tasks to enact it "
                        "(these human-requested tasks intentionally bypass max_decomposition_tasks).\n"
                        "Respond with:\n"
                        "1. A concise 1-3 sentence summary of how you are enacting this direction.\n"
                        f"2. A line containing exactly `NEW_TASKS:` followed by {count_clause}:\n"
                        "   TYPE | DIFFICULTY | TITLE | description | depends_on: none\n"
                        "   (TYPE must be one of the configured agent types; DIFFICULTY is easy, medium, or hard.)"
                    )
                    raw = await self._judge_chat(
                        sys_prompt,
                        f"SWARM STATE:\n{snapshot}\n\nNEW HUMAN DIRECTION:\n{prompt}",
                    )
                    reply, task_part = (raw.split("NEW_TASKS:", 1) + [""])[:2] if "NEW_TASKS:" in raw else (raw, raw)
                    collected = self._parse_decomposition(task_part, allowed_types=self._effective_agent_types())[:target_n]
                    # If the user requested an explicit count and the first batch returned fewer, top up in up to 2 extra passes.
                    seen_titles = {str(self._unpack_item(it)[0]).strip().lower() for it in collected}
                    for _extra in range(2):
                        if req_count <= 0 or len(collected) >= target_n:
                            break
                        rem = target_n - len(collected)
                        already = ", ".join(str(self._unpack_item(it)[0]) for it in collected)
                        extra_raw = await self._judge_chat(
                            sys_prompt,
                            (
                                f"SWARM STATE:\n{snapshot}\n\nNEW HUMAN DIRECTION:\n{prompt}\n\n"
                                f"Already drafted ({len(collected)}/{target_n}): {already}\n"
                                f"Generate EXACTLY {rem} MORE distinct non-duplicate tasks after `NEW_TASKS:`."
                            ),
                        )
                        extra_part = extra_raw.split("NEW_TASKS:", 1)[1] if "NEW_TASKS:" in extra_raw else extra_raw
                        more = self._parse_decomposition(extra_part, allowed_types=self._effective_agent_types())
                        added_any = False
                        for it in more:
                            t_key = str(self._unpack_item(it)[0]).strip().lower()
                            if t_key and t_key not in seen_titles:
                                seen_titles.add(t_key)
                                collected.append(it)
                                added_any = True
                                if len(collected) >= target_n:
                                    break
                        if not added_any:
                            break
                    if collected:
                        created_ids = await self._create_batch(c, collected, parent=None)
                    reply = reply.strip() or (
                        f"Created {len(created_ids)} task(s) from your direction." if created_ids else raw.strip()
                    )
                else:
                    q_cap = req_count if req_count > 0 else 20
                    sys_prompt = (
                        "You are the Erebor Research Orchestrator answering a human operator's question or "
                        "instruction about the current research swarm.\n"
                        "- Ground every factual claim (task #IDs, counts, spend, status, KG entities) strictly in SWARM STATE.\n"
                        "- Be concise, direct, and actionable.\n"
                        "- ONLY if the operator explicitly asks you to create/add/queue new tasks, append a line "
                        f"`NEW_TASKS:` followed by the requested number of pipe-delimited tasks (up to {q_cap}; "
                        "human-requested tasks bypass max_decomposition_tasks):\n"
                        "  TYPE | DIFFICULTY | TITLE | description | depends_on: none\n"
                        "- Otherwise do NOT output `NEW_TASKS:`."
                    )
                    raw = await self._judge_chat(
                        sys_prompt,
                        f"SWARM STATE:\n{snapshot}\n\nHUMAN MESSAGE:\n{prompt}",
                    )
                    if "NEW_TASKS:" in raw:
                        reply_part, task_part = raw.split("NEW_TASKS:", 1)
                        items = self._parse_decomposition(task_part, allowed_types=self._effective_agent_types())[:q_cap]
                        if items:
                            created_ids = await self._create_batch(c, items, parent=None)
                        reply = reply_part.strip() or f"Created {len(created_ids)} task(s)."
                    else:
                        reply = raw.strip()
                if created_ids:
                    self._completion_asked = False
                    try:
                        await c.tool("set_run_steering", awaiting_steering=False)
                    except Exception:  # noqa: BLE001
                        pass
                await c.tool(
                    "reply_orchestrator_message",
                    message_id=int(mid),
                    response=reply,
                    status="answered",
                    tasks_created=created_ids,
                )
                note = f" (created tasks {created_ids})" if created_ids else ""
                console(f"human {kind} #{mid}: answered{note}")
                log.info("answered human %s #%s%s", kind, mid, note)
            except Exception as exc:  # noqa: BLE001
                err_text = f"Error handling {kind}: {type(exc).__name__}: {exc}"
                log.warning("failed human %s #%s: %s", kind, mid, exc)
                try:
                    await c.tool(
                        "reply_orchestrator_message",
                        message_id=int(mid),
                        response=err_text,
                        status="error",
                        tasks_created=[],
                    )
                except Exception:  # noqa: BLE001
                    pass

    async def _tick(self, c: EreborClient, *, background_verify: bool = False) -> None:
        tasks = _loads(await c.resource("erebor://tasks")) or []
        run = _loads(await c.resource("erebor://run")) or {}
        self.question = run.get("question", self.question)
        self._steering_direction = str(run.get("steering_direction") or "").strip()

        # Keep _seen_proposed / _seen_completed bounded to tasks still in those states,
        # so an externally requeued task is verified again when it completes.
        self._seen_proposed &= {t["id"] for t in tasks if t["state"] == "proposed"}
        self._seen_completed &= {t["id"] for t in tasks if t["state"] == "completed"}
        self._given_up &= {t["id"] for t in tasks if t["state"] == "failed"}

        self._log_tick_summary(run, tasks)
        await self._handle_orchestrator_messages(c, run, tasks)
        if await self._check_stop_or_budget(c, run):
            return

        await self._reclaim_expired_leases(c, tasks)

        if run.get("status") == "paused":
            self._paused = True
            await self._verify_completed_tasks(c, tasks, background=background_verify)
            await self._hb(c, "paused", "run is paused (verifying completed tasks)")
            return
        self._paused = False

        # 0. Create work: decompose the question into sub-tasks when idle
        await self._create_work(c, run)

        # 1. Vet proposed
        await self._vet_proposed_tasks(c, tasks)

        # 2. Verify completed
        await self._verify_completed_tasks(c, tasks, background=background_verify)

        # 3. Failure handling
        await self._handle_failed_tasks(c, tasks)

        # 4. Completion / final report
        await self._check_completion(c, run, tasks)

        # 5. Show agents that can work the queue (agents launch independently via `erebor agent`)
        await self._check_agent_availability(c, tasks)

    # ------------------------------------------------ create work
    _ALLOWED_AGENT_TYPES = set(ALLOWED_AGENT_TYPES)

    def _effective_agent_types(self) -> set[str]:
        """Return allowed agent type IDs from orchestrator.toml [[agent_types]] (or built-in defaults)."""
        custom = {str(t.id).strip().lower() for t in self._configured_agent_types() if getattr(t, "id", "").strip()}
        return custom if custom else set(self._ALLOWED_AGENT_TYPES)

    def _configured_roles_block(self) -> str:
        """Render the actual configured [[agent_types]] (excluding synthesis) for decompose/expand prompts."""
        types_list = self._configured_agent_types()
        if not types_list:
            return ""
        lines = ["Configured agent types and their actual tools (use ONLY these TYPE values):"]
        for t in types_list:
            tid = str(getattr(t, "id", "") or "").strip().lower()
            if not tid or tid == "synthesis":
                continue
            tools = list(getattr(t, "tools", None) or [])
            desc = " ".join(str(getattr(t, "description", "") or "").split())[:140]
            lines.append(f"  - {tid}: tools={tools + ['search_context', 'query_graph']} — {desc}")
        return "\n".join(lines) if len(lines) > 1 else ""

    @staticmethod
    def _map_agent_type(tok: str, allowed: set[str] | None = None) -> str:
        return map_agent_type(tok, allowed=allowed)

    async def _create_work(self, c: EreborClient, run: dict) -> None:
        """Create the initial decomposition (once), then iteratively expand the tree toward
        max_decomposition_tasks. Orchestrator sub-tasks are queued directly (auto-approved)."""
        if run.get("status") != "running" or not self.question:
            return
        tasks = _loads(await c.resource("erebor://tasks")) or []
        if self._decomposed_question != self.question:
            active = [t for t in tasks if t["state"] in ("proposed", "queued", "running", "failed", "completed", "verified")]
            if active:
                if not self._warned_skip:
                    console(f"create-work: skipped initial decomposition (already {len(active)} active task(s)); continuing expansion")
                    self._warned_skip = True
                self._decomposed_question = self.question
            else:
                self._warned_skip = False
                raw_items = await self._decompose_question(self.question)
                items = [self._unpack_item(it) for it in raw_items]
                await self._create_batch(c, items, parent=None)
                self._decomposed_question = self.question
                mix = self._format_batch_mix(raw_items, items)
                console(f"create-work: decomposed question into {len(items)} sub-task(s) [{mix}]", to_log=False)
                log.info("decomposed question into %s sub-task(s) [%s]: %s", len(items), mix, self.question)
        await self._expand_work(c, run=run)
        await self._maybe_cross_pollinate(c, run, tasks)

    async def _maybe_cross_pollinate(self, c: EreborClient, run: dict, tasks: list) -> list[int]:
        """Periodically spawn 1–2 cross-branch synthesis / conjecture-testing tasks seeded by KG bridges."""
        if (
            run.get("status") != "running"
            or (self.planner_llm or self.llm) is None
            or self._cross_pollination_interval <= 0
            or self._expansion_stopped
        ):
            return []
        verified = [t for t in tasks if t.get("state") == "verified"]
        v_count = len(verified)
        if v_count < self._last_cross_pollination_verified + self._cross_pollination_interval:
            return []
        ceiling = int(self.cfg.max_decomposition_tasks or 0)
        non_removed = sum(1 for t in tasks if t.get("state") != "removed")
        if ceiling > 0 and non_removed >= ceiling:
            self._last_cross_pollination_verified = v_count
            return []

        try:
            bridges = _loads(await c.tool("get_kg_bridges", limit=10)) or {}
        except Exception:  # noqa: BLE001
            return []
        shared = bridges.get("shared_bridges") or []
        c_chains = bridges.get("contradiction_chains") or []
        tve = bridges.get("theory_vs_empirical") or {}
        if not shared and not c_chains:
            return []

        self._last_cross_pollination_verified = v_count
        lines = [
            f"Research question: {self.question}",
            f"Verified tasks completed so far: {v_count}",
            "Cross-Task KG Shared-Symbol / Shared-Assumption Bridges:",
        ]
        for b in shared[:8]:
            lines.append(f"  - {b.get('hub')} (spans {b.get('task_count')} tasks): {', '.join(b.get('linked') or [])}")
        if c_chains:
            lines.append("Contradiction Propagation Chains:")
            for ch in c_chains[:6]:
                lines.append(f"  - {ch.get('chain')}" + (f" ({ch.get('detail')})" if ch.get("detail") else ""))
        th_only = tve.get("theory_only_examples") or []
        if th_only:
            lines.append(f"Theory-only claims lacking empirical benchmarks: {', '.join(th_only[:6])}")
        recent_titles = [str(t.get("title") or "") for t in verified[-15:]]
        if recent_titles:
            lines.append("Recent verified task titles (do NOT duplicate): " + "; ".join(recent_titles))
        roles_block = self._configured_roles_block()
        if roles_block:
            lines.append(roles_block)
        role_counts: dict[str, int] = {}
        for t in tasks:
            if t.get("state") != "removed":
                role = str(t.get("required_agent_type") or "").strip().lower()
                if role:
                    role_counts[role] = role_counts.get(role, 0) + 1
        role_mix = self._role_mix_guidance(role_counts, int(self.cfg.max_decomposition_tasks or 0))
        if role_mix:
            lines.append(role_mix)
        if self._steering_direction:
            lines.append(self._direction_block().strip())

        sys_prompt = (
            "You are the Erebor Research Orchestrator designing high-leverage CROSS-POLLINATION tasks.\n"
            "Inspect the Knowledge Graph's cross-task shared-symbol bridges, contradiction propagation chains, "
            "and theory-only gaps below. Propose 1 to 2 novel, concrete tasks that:\n"
            "  (a) Formulate and prove or empirically test a NEW unifying conjecture/bound linking two separate branches, OR\n"
            "  (b) Empirically benchmark a theory-only claim or test how a refutation propagates to downstream constructions, OR\n"
            "  (c) When a benchmark reveals a primary regime where a random/trivial baseline still beats engineered methods, "
            "diagnose why and propose a targeted improved design + head-to-head benchmark to close that gap.\n"
            "Output ONLY 1–2 pipe-delimited task lines in the exact format:\n"
            "TYPE | DIFFICULTY | TITLE | detailed actionable description with explicit success criteria | depends_on: none"
        )
        llm = self.planner_llm or self.llm
        assert llm is not None
        try:
            answer = await self._judge_for(
                self._planner_llm_cfg(),
                lambda: llm.chat(
                    [
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": "\n".join(lines)},
                    ]
                )
            )
        except Exception as exc:  # noqa: BLE001
            log.warning("cross-pollination LLM call failed: %s", exc)
            return []
        if getattr(llm, "last_from_reasoning", False):
            return []
        raw_items = self._parse_decomposition(answer, allowed_types=self._effective_agent_types())[:2]
        if not raw_items:
            return []
        if ceiling > 0:
            raw_items = raw_items[: max(0, ceiling - non_removed)]
        if not raw_items:
            return []
        items = [self._unpack_item(it) for it in raw_items]
        created = await self._create_batch(c, items, parent=None)
        if created:
            console(f"cross-pollination: spawned {len(created)} cross-branch synthesis task(s) at {v_count} verified (#{created})")
            log.info("cross-pollination spawned %s task(s) at %s verified: %s", len(created), v_count, created)
        return created

    async def _completion_evidence(self, c: EreborClient, tasks: list) -> str:
        """Assemble verified findings plus KG structural gaps and run-state coverage for completion judgement."""
        _ver, digest = await self._findings_digest(c, tasks)
        parts = [digest] if digest else []
        state_counts: dict[str, int] = {}
        role_verified: dict[str, int] = {}
        for t in tasks:
            st = str(t.get("state") or "")
            if st == "removed":
                continue
            state_counts[st] = state_counts.get(st, 0) + 1
            if st == "verified":
                role = str(t.get("required_agent_type") or "").strip().lower()
                if role:
                    role_verified[role] = role_verified.get(role, 0) + 1
        if state_counts:
            summary = ", ".join(f"{k}={v}" for k, v in sorted(state_counts.items()))
            if role_verified:
                roles_str = ", ".join(f"{k}={v}" for k, v in sorted(role_verified.items()))
                summary += f" | verified by role: {roles_str}"
            parts.append(f"Run task coverage: {summary}")
        kg_ctx = await self._kg_context_for(c, query="", limit=15)
        if kg_ctx:
            parts.append(f"Canonical Knowledge Graph:\n{kg_ctx}")
        try:
            bridges = _loads(await c.tool("get_kg_bridges", limit=10)) or {}
        except Exception:  # noqa: BLE001
            bridges = {}
        gap_lines: list[str] = []
        for ch in (bridges.get("contradiction_chains") or [])[:6]:
            detail = f" ({ch.get('detail')})" if ch.get("detail") else ""
            gap_lines.append(f"  - Contradiction: {ch.get('chain')}{detail}")
        tve = bridges.get("theory_vs_empirical") or {}
        th_only = tve.get("theory_only_examples") or []
        if th_only:
            gap_lines.append(
                "  - Theory-only claims lacking empirical benchmarks: " + ", ".join(str(x) for x in th_only[:8])
            )
        if gap_lines:
            parts.append("Open Knowledge Graph Structural Gaps:\n" + "\n".join(gap_lines))
        return "\n\n".join(parts)

    async def _maybe_early_stop(self, c: EreborClient, tasks: list, ceiling: int) -> bool:
        """Check whether verified findings already thoroughly answer the research question.

        When `allow_early_stop` is enabled and a real LLM is configured, periodically asks
        `_decide_complete` once a substantial verified foundation exists (scaled with
        `ceiling`, with no pending verification/failure queue or unfinished reviewer audit,
        and every 8 newly verified tasks thereafter) so the orchestrator only halts DAG
        expansion early when the question is thoroughly completed.
        """
        if not getattr(self.cfg, "allow_early_stop", False) or not self.llm:
            return False
        verified_count = sum(1 for t in tasks if t.get("state") == "verified")
        if ceiling and ceiling >= 60:
            min_verified = max(15, min(50, ceiling // 4))
        elif ceiling:
            min_verified = max(8, ceiling // 3)
        else:
            min_verified = 15
        if verified_count < min_verified:
            return False
        if verified_count - self._last_early_stop_verified < 8:
            return False
        # Do not halt while tasks are still awaiting verification or failure handling.
        if any(t.get("state") in ("completed", "failed") for t in tasks):
            return False
        # If a reviewer role is configured or present in the DAG, require at least one
        # verified reviewer audit and no active reviewer audits still in flight.
        configured_roles = {
            str(getattr(at, "id", "") or getattr(at, "name", "") or "").strip().lower()
            for at in (getattr(self.cfg, "agent_types", None) or [])
        }
        task_roles = {str(t.get("required_agent_type") or "").strip().lower() for t in tasks if t.get("required_agent_type")}
        if "reviewer" in configured_roles or "reviewer" in task_roles:
            reviewer_tasks = [
                t for t in tasks
                if str(t.get("required_agent_type") or "").strip().lower() == "reviewer"
                and t.get("state") != "removed"
            ]
            has_verified_review = any(t.get("state") == "verified" for t in reviewer_tasks)
            has_pending_review = any(t.get("state") in ("queued", "running", "completed") for t in reviewer_tasks)
            if not has_verified_review or has_pending_review:
                return False
        self._last_early_stop_verified = verified_count
        combined = await self._completion_evidence(c, tasks)
        if await self._decide_complete(combined):
            self._expansion_stopped = True
            msg = f"early-stop: research question thoroughly answered ({verified_count} verified tasks); halting further DAG expansion"
            console(f"create-work: {msg}")
            log.info(msg)
            await self._hb(c, "running", "early-stop: halting DAG expansion", f"{verified_count} verified tasks")
            return True
        return False

    async def _expand_work(self, c: EreborClient, run: dict | None = None) -> None:
        """Expand one verified node per call, growing the DAG toward max_decomposition_tasks
        (or fulfilling a human-steered `expand_request` from the dashboard)."""
        expand_req = int((run or {}).get("expand_request") or 0)
        tasks = _loads(await c.resource("erebor://tasks")) or []
        ceiling = int(self.cfg.max_decomposition_tasks or 0)
        max_depth = int(self.cfg.max_decomposition_depth or 10)
        if expand_req > 0:
            per_call = min(max(1, int(self.cfg.max_decomposition_per_call or 15)), expand_req)
        else:
            if self._expansion_stopped:
                return
            if ceiling and len(tasks) >= ceiling:
                return
            max_queued = int(getattr(self.cfg, "max_queued_tasks", 10) or 0)
            if max_queued > 0:
                queued_count = sum(1 for t in tasks if t.get("state") == "queued")
                if queued_count >= max_queued:
                    return
            if await self._maybe_early_stop(c, tasks, ceiling):
                return
            decomp_per_call = max(1, int(self.cfg.max_decomposition_per_call or 15))
            exp_per_call = int(getattr(self.cfg, "max_expansion_per_call", 0) or 0)
            per_call = min(decomp_per_call, exp_per_call) if exp_per_call > 0 else decomp_per_call
            if ceiling:
                per_call = min(per_call, ceiling - len(tasks))
            if per_call <= 0:
                return
        # Grounded expansion: only expand `verified` tasks whose DAG depth from roots is under the cap.
        expandable = [
            t for t in tasks
            if t.get("state") == "verified"
            and not t.get("children_generated")
            and int(t.get("dag_depth") or 0) < max_depth
        ]
        if not expandable and expand_req > 0:
            # Human explicitly requested more tasks: allow expanding the highest-priority verified task.
            expandable = [t for t in tasks if t.get("state") == "verified"]
        if not expandable:
            return
        expandable.sort(
            key=lambda t: (
                int(t.get("dag_depth") or 0),
                -int(t.get("priority") or 0),
                int(t.get("id") or 0),
            )
        )
        target = expandable[0]
        target = await self._full(c, target["id"]) or target  # full description/result for meaningful expansion
        existing_titles = [
            str(t.get("title") or "")
            for t in tasks
            if t.get("state") != "removed" and t.get("title")
        ]
        diff_counts = {d: 0 for d in TASK_DIFFICULTIES}
        role_counts: dict[str, int] = {}
        for t in tasks:
            if t.get("state") != "removed":
                diff_counts[normalize_difficulty(t.get("difficulty"))] += 1
                role = str(t.get("required_agent_type") or "").strip().lower()
                if role:
                    role_counts[role] = role_counts.get(role, 0) + 1
        kg_ctx = await self._kg_context_for(c, query=target.get("title") or "", limit=15)
        raw_items = await self._call_compat(
            self._expand_topic, target, per_call, existing_titles, diff_counts, kg_ctx, role_counts
        )
        if not raw_items:
            await c.tool("set_children_generated", task_id=target["id"])
            if expand_req > 0:
                await c.tool("set_run_steering", awaiting_steering=True, consume_expand=expand_req)
            return
        items = [self._unpack_item(it) for it in raw_items][:per_call]
        await self._create_batch(c, items, parent=target["id"])
        await c.tool("set_children_generated", task_id=target["id"])
        if expand_req > 0:
            self._completion_asked = False
            self._expansion_stopped = False
            await c.tool("set_run_steering", awaiting_steering=False, consume_expand=len(items))
        mix = self._format_batch_mix(raw_items[:len(items)], items)
        console(f"create-work: expanded #{target['id']} '{target['title'][:40]}' into {len(items)} sub-task(s) [{mix}]", to_log=False)
        log.info("expanded task #%s '%s' into %s sub-task(s) [%s]", target["id"], target["title"][:40], len(items), mix)

    def _role_mix_guidance(self, role_counts: dict[str, int] | None = None, ceiling: int = 0) -> str:
        """Build a soft target-mix prompt line for agent types (mirroring difficulty_target)."""
        raw_tgt = getattr(self.cfg, "agent_type_target", None) or {}
        if not raw_tgt:
            return ""
        allowed = self._effective_agent_types()
        if allowed:
            tgt = {k: v for k, v in raw_tgt.items() if k in allowed and v > 0}
        else:
            tgt = {k: v for k, v in raw_tgt.items() if v > 0}
        if not tgt:
            return ""
        tgt_sum = sum(tgt.values()) or 100
        norm_pct = {k: round(100 * v / tgt_sum) for k, v in tgt.items()}
        target_str = ", ".join(f"{k}={norm_pct[k]}%" for k in norm_pct)
        if not role_counts:
            scope = f"all {ceiling} planned tasks" if ceiling > 0 else "the full plan"
            return (
                f"Overall agent-type target across {scope}: {target_str}. "
                "Keep the swarm balanced as a research factory rather than over-concentrating on a single role."
            )
        total = sum(role_counts.values())
        if total <= 0:
            return ""
        counts_str = ", ".join(f"{k}={role_counts.get(k, 0)} ({round(100 * role_counts.get(k, 0) / total)}%)" for k in norm_pct)
        deficits = [
            (norm_pct[k] - (100 * role_counts.get(k, 0) / total), k)
            for k in norm_pct
        ]
        under = [k for gap, k in sorted(deficits, reverse=True) if gap >= 3.0]
        under_hint = (
            f" Underrepresented roles to prioritize when substantively relevant: {', '.join(under)}."
            if under
            else ""
        )
        return (
            f"Current agent-type mix ({total} tasks): {counts_str}. "
            f"Target mix across the full plan: {target_str}.{under_hint}"
        )

    async def _expand_topic(
        self,
        topic: dict,
        per_call: int,
        existing_titles: list[str] | None = None,
        difficulty_counts: dict[str, int] | None = None,
        kg_context: str = "",
        role_counts: dict[str, int] | None = None,
    ) -> list[tuple[str, str, str, set[int], str]]:
        llm = self.planner_llm or self.llm
        if not llm:
            return []
        lines = [
            f"Research question: {self.question}",
            f"Topic to expand: {topic['title']}",
            f"Existing description: {topic['description']}",
        ]
        if topic.get("result"):
            lines.append(f"Prior findings on this topic:\n{self._result_snippet(str(topic['result']), limit=3000)}")
        if kg_context:
            lines.append(
                "Verified Knowledge Graph entities & relations (reuse canonical symbols/assumptions and target open gaps or CONTRADICTS links):\n"
                + kg_context
            )
        if existing_titles:
            lines.append(f"Existing tasks in the plan (do NOT duplicate these):\n- " + "\n- ".join(existing_titles[:40]))
        if difficulty_counts:
            total = sum(difficulty_counts.values())
            if total > 0:
                e, m, h = difficulty_counts.get("easy", 0), difficulty_counts.get("medium", 0), difficulty_counts.get("hard", 0)
                tgt = self.cfg.difficulty_target or {"easy": 55, "medium": 30, "hard": 15}
                ceiling = int(self.cfg.max_decomposition_tasks or 0)
                if ceiling > 0:
                    te = round(ceiling * tgt.get("easy", 55) / 100)
                    tm = round(ceiling * tgt.get("medium", 30) / 100)
                    th = round(ceiling * tgt.get("hard", 15) / 100)
                    lines.append(
                        f"Plan progress: {total}/{ceiling} tasks (easy={e}, medium={m}, hard={h}). "
                        f"Overall target across all {ceiling} tasks: ~{te} easy ({tgt.get('easy', 55)}%), "
                        f"~{tm} medium ({tgt.get('medium', 30)}%), ~{th} hard ({tgt.get('hard', 15)}%). "
                        "Match each task's true difficulty honestly — never label a proof, lemma, or full benchmark "
                        "as `easy`; when more `easy` tasks are needed, design genuinely atomic `easy` building blocks."
                    )
                else:
                    lines.append(
                        f"Current plan difficulty counts ({total} tasks): easy={e}, medium={m}, hard={h}. "
                        f"Overall target across the full plan: "
                        f"~{tgt.get('easy', 55)}% easy, ~{tgt.get('medium', 30)}% medium, ~{tgt.get('hard', 15)}% hard. "
                        "Label each task honestly by its true difficulty — never downgrade a hard proof or benchmark to `easy`."
                    )
        roles_block = self._configured_roles_block()
        if roles_block:
            lines.append(roles_block)
        role_mix = self._role_mix_guidance(role_counts, int(self.cfg.max_decomposition_tasks or 0))
        if role_mix:
            lines.append(role_mix)
        if self._steering_direction:
            lines.append(self._direction_block().strip())
        lines.append(f"Produce up to {per_call} dependent sub-tasks in the required format.")
        answer = await self._judge_for(
            self._planner_llm_cfg(),
            lambda: llm.chat(
                [
                    {"role": "system", "content": self._prompt("expand")},
                    {"role": "user", "content": "\n".join(lines)},
                ]
            ),
        )
        if getattr(llm, "last_from_reasoning", False):
            return []
        return self._parse_decomposition(answer, allowed_types=self._effective_agent_types())[:per_call]

    @staticmethod
    def _rewrite_batch_refs(desc: str, created: list[int | None]) -> str:
        return rewrite_batch_refs(desc, created)

    @staticmethod
    def _format_batch_mix(raw_items: list, adjusted_items: list) -> str:
        """Summarize easy/medium/hard counts and how many items the difficulty curve adjusted."""
        counts = {"easy": 0, "medium": 0, "hard": 0}
        adjusted = 0
        for raw, adj in zip(raw_items, adjusted_items):
            r_diff = unpack_item(raw)[4]
            a_diff = unpack_item(adj)[4]
            counts[a_diff] = counts.get(a_diff, 0) + 1
            if r_diff != a_diff:
                adjusted += 1
        base = f"easy={counts['easy']}, medium={counts['medium']}, hard={counts['hard']}"
        return f"{base}; curve_adjusted={adjusted}" if adjusted else base

    @staticmethod
    def _unpack_item(item: tuple) -> tuple[str, str, str, set[int], str]:
        return unpack_item(item)

    def _apply_difficulty_curve(
        self,
        items: list,
        existing_tasks: list | None = None,
        is_initial: bool = False,
    ) -> list[tuple[str, str, str, set[int], str]]:
        """Normalize unpacked items without downgrading LLM-assigned difficulties.

        The orchestrator LLM is prompted with the current and target difficulty distribution
        so it designs tasks in the right mix directly rather than having hard/medium tasks
        forcibly relabeled down to `easy`.
        """
        if not items:
            return []
        return [self._unpack_item(it) for it in items]

    async def _wire_batch_dependencies(
        self, c: EreborClient, created: list[int | None], items: list, extra_parent: int | None = None
    ) -> None:
        """Wire intra-batch `#k` 1-based references and an optional shared `extra_parent`."""
        for i, item in enumerate(items):
            _t, desc, _a, refs, _d = self._unpack_item(item)
            tid = created[i]
            if tid is None:
                continue
            rewritten = self._rewrite_batch_refs(desc, created)
            if rewritten != desc:
                await c.tool("edit_task_description", task_id=tid, description=rewritten)
            parents = {
                p
                for k in refs
                if 1 <= k <= len(created) and k - 1 != i
                for p in [created[k - 1]]
                if p is not None
            }
            if extra_parent is not None:
                parents.add(extra_parent)
            if parents:
                await c.tool("add_dependencies", task_id=tid, parent_ids=sorted(parents))

    async def _create_batch(self, c: EreborClient, items: list, parent: int | None) -> list[int]:
        """Create a batch of tasks (directly queued) and wire depends_on (intra-batch #k refs + parent)."""
        created: list[int | None] = []
        for item in items:
            title, desc, agent_type, _refs, difficulty = self._unpack_item(item)
            res = await c.tool(
                "create_task",
                title=title,
                description=desc,
                required_agent_type=agent_type,
                priority=50,
                difficulty=difficulty,
            )
            info = _loads(res) or {}
            created.append((info.get("task") or {}).get("id"))
        await self._wire_batch_dependencies(c, created, items, extra_parent=parent)
        return [int(tid) for tid in created if tid is not None]

    async def _decompose_question(self, question: str) -> list[tuple[str, str, str, set[int], str]]:
        """Return a list of (title, description, agent_type, depends_on_refs, difficulty) sub-tasks."""
        llm = self.planner_llm or self.llm
        if llm:
            tgt = self.cfg.difficulty_target or {"easy": 55, "medium": 30, "hard": 15}
            ceiling = int(self.cfg.max_decomposition_tasks or 0)
            per_call = max(1, int(self.cfg.max_decomposition_per_call or 15))
            if ceiling > 0:
                per_call = min(per_call, ceiling)
            plan_scope = f"all {ceiling} planned tasks" if ceiling > 0 else "the full plan"
            roles_block = self._configured_roles_block()
            roles_part = f"\n{roles_block}\n" if roles_block else "\n"
            role_mix = self._role_mix_guidance(None, ceiling)
            role_mix_part = f"\n{role_mix}" if role_mix else ""
            answer = await self._judge_chat(
                self._prompt("decompose"),
                (
                    f"Research question: {question}\n"
                    f"Batch size: emit up to {per_call} atomic sub-tasks (aim for ~{per_call} distinct "
                    "tasks across the stages proportionally)."
                    f"{roles_part}"
                    f"Overall difficulty target across {plan_scope}: "
                    f"~{tgt.get('easy', 55)}% easy, "
                    f"~{tgt.get('medium', 30)}% medium, ~{tgt.get('hard', 15)}% hard."
                    f"{role_mix_part}"
                    f"{self._direction_block()}"
                ),
                llm=llm,
                timeout=self._judge_timeout(self._planner_llm_cfg()),
            )
            if not getattr(llm, "last_from_reasoning", False):
                parsed = self._parse_decomposition(answer, allowed_types=self._effective_agent_types())[:per_call]
                if parsed:
                    return parsed
        # heuristic fallback (no intra-batch dependencies)
        return [
            (f"Define the scope: {question}", "Restate the research question and define what an answer must cover.", "planner", set(), "medium"),
            (f"Research background: {question}", "Gather background context and prior work relevant to the question.", "research", set(), "easy"),
            (f"Gather evidence: {question}", "Search for concrete facts, methods, and data that bear on the question.", "research", set(), "medium"),
            (f"Synthesize an answer: {question}", "Combine the gathered findings into a coherent answer to the question.", "synthesis", set(), "medium"),
        ]

    @staticmethod
    def _extract_refs(text: str) -> set[int]:
        return extract_refs(text)

    @staticmethod
    def _needs_code_execution(title: str, desc: str) -> bool:
        return needs_code_execution(title, desc)

    @staticmethod
    def _parse_decomposition(answer: str, allowed_types: set[str] | None = None) -> list[tuple[str, str, str, set[int], str]]:
        return parse_decomposition(answer, allowed_types=allowed_types)

    def _clarified(self, task: dict, note: str, verdict: str = "requeue") -> str:
        raw_desc = str(task.get("description") or "")
        if "verification timed out" in note or "unparseable judge output" in note:
            return raw_desc
        base = re.sub(r"\n\[orchestrator note:.*\]\s*$", "", raw_desc, flags=re.DOTALL)
        if verdict == "newtask":
            guidance = (
                f"Previous attempt was incomplete: {note}. "
                "Build on your prior partial output and complete the missing part using your available tools; "
                "if a requested detail is not accessible in search snippets/abstracts or stdlib Python, "
                "provide the closest verifiable evidence and explicitly state the tool limit."
            )
        else:
            guidance = (
                f"Previous attempt was rejected: {note}. "
                "Redo the task using only verifiable evidence from your available tools."
            )
        return f"{base}\n[orchestrator note: {guidance}]"

    async def _replace_failed_task(self, c: EreborClient, t: dict) -> None:
        """After giving up on a task at the requeue cap, spawn rewritten / split
        replacement sub-task(s) and re-wire the failed task's dependents to them.

        Bounded by max_followup_depth: a rewrite is only spawned while the task is under
        the depth cap, so the rewrite chain cannot loop forever.
        """
        tid = int(t["id"])
        if tid in self._rewriting_tasks:
            log.info("rewrite already in progress for task %s; skipping duplicate", tid)
            return
        self._given_up.add(tid)
        self._rewriting_tasks.add(tid)
        try:
            depth = int(t.get("followup_depth", 0) or 0)
            max_depth = int(self.cfg.max_followup_depth or 0)
            if max_depth and depth >= max_depth:
                console(f"rewrite skipped for #{tid} (follow-up depth {depth} >= {max_depth})")
                log.warning("rewrite skipped for task %s at follow-up depth %s", tid, depth)
                return

            t = await self._full(c, tid) or t  # full description for the rewrite prompt
            if t.get("followups"):
                log.info("task %s already has follow-up replacements; skipping duplicate rewrite", tid)
                return
            reasons = await self._failure_reasons(c, tid)
            items = self._rewrite_task(t, reasons)
            if inspect.isawaitable(items):
                items = await items
            if not items:
                items = self._fallback_rewrite(t, reasons)
            if not items:
                return
            await self._create_rewrites(c, t, items)
            console(f"rewrote failed task #{tid} into {len(items)} replacement task(s)")
        finally:
            self._rewriting_tasks.discard(tid)

    async def _failure_reasons(self, c: EreborClient, task_id: int) -> list[str]:
        try:
            detail = _loads(await c.tool("get_task_detail", task_id=task_id)) or {}
        except Exception:  # noqa: BLE001
            return []
        notes = [
            (v.get("note") or "").strip()
            for v in detail.get("verdicts") or []
            if (v.get("note") or "").strip()
        ]
        return notes[-8:]  # the most recent attempts are the most relevant

    async def _rewrite_task(self, t: dict, reasons: list[str]) -> list[tuple[str, str, str, set[int], str]]:
        """Ask the LLM to clarify or split the failed task. Returns parsed sub-tasks."""
        llm = self.planner_llm or self.llm
        if not llm:
            return []
        reasons_text = "\n".join(f"- {r[:200]}" for r in reasons) or "(no prior failure notes)"
        try:
            answer = await self._judge_for(
                self._planner_llm_cfg(),
                lambda: llm.chat(
                    [
                        {"role": "system", "content": self._prompt("rewrite")},
                        {"role": "user", "content": (
                            f"Original task #{t['id']}: {t['title']}\n"
                            f"Original description:\n{t['description']}\n\n"
                            f"Failure reasons from previous attempts:\n{reasons_text}"
                        )},
                    ]
                )
            )
        except Exception as exc:  # noqa: BLE001
            log.warning("rewrite LLM call failed for task %s: %s", t["id"], exc)
            return []
        if getattr(llm, "last_from_reasoning", False):
            return []
        return self._parse_decomposition(answer, allowed_types=self._effective_agent_types())

    def _fallback_rewrite(self, t: dict, reasons: list[str]) -> list[tuple[str, str, str, set[int], str]]:
        """No-LLM fallback: one clarified task carrying the original + why it failed."""
        reasons_text = "\n".join(f"- {r[:200]}" for r in reasons) or "(no prior failure notes)"
        desc = (
            f"REPLACES failed task #{t['id']} ('{t['title']}').\n"
            f"Original description:\n{t['description']}\n\n"
            f"Why it failed:\n{reasons_text}\n\n"
            "Produce the outcome described above, addressing the noted failure reasons."
        )
        atype = Orchestrator._map_agent_type(t.get("required_agent_type") or "", allowed=self._effective_agent_types())
        return [(t["title"], desc, atype, set(), self._next_difficulty(t.get("difficulty")))]

    async def _create_rewrites(self, c: EreborClient, orig: dict, items: list) -> None:
        """Create rewrite sub-tasks (queued, followup_of=orig), wire intra-batch deps,
        then re-wire the failed task's dependents to the replacements."""
        created: list[int | None] = []
        prefix = f"REPLACES failed task #{orig['id']} ('{orig['title']}').\n"
        min_diff = self._next_difficulty(orig.get("difficulty"))
        unpacked = [self._unpack_item(it) for it in items]
        for i, (title, desc, agent_type, _refs, item_diff) in enumerate(unpacked, start=1):
            numbered = f"{orig['id']}.{i:02d} {title}"
            body = prefix + desc
            res = await c.tool(
                "create_task",
                title=numbered,
                description=body,
                required_agent_type=agent_type,
                priority=int(orig.get("priority", 0)),
                followup_of=orig["id"],
                difficulty=max_difficulty(item_diff, min_diff),
            )
            info = _loads(res) or {}
            created.append((info.get("task") or {}).get("id"))
        new_ids = [tid for tid in created if tid is not None]
        if not new_ids:
            return
        for i, (_t, desc, _a, _refs, _d) in enumerate(unpacked):
            tid = created[i]
            new_body = prefix + self._rewrite_batch_refs(desc, created)
            if tid is not None and new_body != prefix + desc:
                await c.tool("edit_task_description", task_id=tid, description=new_body)
        await self._wire_batch_dependencies(
            c, created, [(t, "", a, r, d) for (t, _desc, a, r, d) in unpacked]
        )
        # re-wire dependents of the failed task onto the replacements
        await self._rewire_dependents(c, orig["id"], new_ids)

    async def _rewire_dependents(self, c: EreborClient, old_task_id: int, new_ids: list[int]) -> None:
        """Re-point every task that depended on `old_task_id` onto the replacement `new_ids`.

        Used when a task is marked incomplete but replacement work was spawned (a follow-up
        or rewrite sub-tasks): its dependents then wait for the replacements to verify instead
        of being permanently blocked by the dead parent.
        """
        if not new_ids:
            return
        try:
            dependents = _loads(await c.tool("get_dependents", task_id=old_task_id)) or []
        except Exception:  # noqa: BLE001
            log.warning("get_dependents failed for task %s; re-wiring skipped", old_task_id)
            return
        for td in dependents:
            try:
                await c.tool("replace_dependencies", task_id=int(td), old_parent_ids=[old_task_id], new_parent_ids=new_ids)
            except Exception as exc:  # noqa: BLE001
                log.warning("failed to re-wire dependents of task %s: %s", td, exc)
        if dependents:
            console(f"re-wired {len(dependents)} dependent(s) of #{old_task_id} onto replacement(s) {new_ids}")
            log.info("re-wired dependents of task %s onto replacements %s", old_task_id, new_ids)

    async def _decide_complete(self, findings: str = "") -> bool:
        llm = self.planner_llm or self.llm
        if not llm:
            return True
        body = f"Question: {self.question}\n"
        if findings:
            body += f"\nVerified findings:\n{findings}\n\n"
        body += "Is the body of verified findings enough to answer? Reply YES or NO."
        answer = await self._judge_for(
            self._planner_llm_cfg(),
            lambda: llm.chat(
                [{"role": "system", "content": self._prompt("decide_complete")},
                 {"role": "user", "content": body}]
            ),
        )
        return answer.strip().upper().startswith("YES")

    async def _build_report(self, c: EreborClient, tasks: list) -> str:
        detailed, digest = await self._findings_digest(c, tasks)
        intro = await self._call_compat(self._report_intro, digest)
        return TaskStore.format_report(detailed, intro=intro)

    async def _report_intro(self, findings: str = "") -> str:
        if self.llm:
            llm = self.llm
            prompt = f"Question: {self.question}\n"
            if findings:
                prompt += f"\nVerified findings:\n{findings}\n\n"
            prompt += "Synthesize the findings into an executive summary that answers the question."
            try:
                return await self._judge(
                    lambda: llm.chat(
                        [{"role": "system", "content": self._prompt("report_intro")},
                         {"role": "user", "content": prompt}]
                    )
                )
            except Exception as exc:  # noqa: BLE001
                log.warning("report intro LLM call failed: %s", exc)
        return self.question or ""

    def _serialize_agent_types(self) -> list[dict[str, Any]]:
        """Serialize [[agent_types]] from orchestrator.toml (embedding custom prompt/skill files for remote workers)."""
        from pathlib import Path
        from .prompts.agent import (
            AGENT_SYSTEM,
            resolve_append_prompt,
            resolve_base_prompt,
            resolve_role_prompt,
        )
        from .skills import discover_skills, resolve_skill_entry

        types_list = getattr(self.cfg, "agent_types", None) or self.agent_types or []
        base_dir = getattr(self.cfg, "config_dir", "") or self.workdir
        prompts_cfg = getattr(self.cfg, "prompts", None)
        skills_cfg = getattr(self.cfg, "skills", None)
        skills_dir = getattr(skills_cfg, "dir", None) if skills_cfg is not None else None
        global_skills = list(getattr(skills_cfg, "global_skills", None) or [])
        global_disabled = {str(s).strip() for s in (getattr(skills_cfg, "disabled_skills", None) or []) if str(s).strip()}
        discovered_catalog = discover_skills(skills_dir=skills_dir, base_dir=base_dir)
        synced_available_skills = [
            {"name": k, "description": info["description"], "content": info["content"]}
            for k, info in discovered_catalog.items()
            if info["source"] != "built-in" and k not in global_disabled
        ]

        resolved_base = resolve_base_prompt(prompts_cfg=prompts_cfg, base_dir=base_dir)
        custom_base = resolved_base if resolved_base != AGENT_SYSTEM else ""
        resolved_append = resolve_append_prompt(prompts_cfg=prompts_cfg, base_dir=base_dir)

        out: list[dict[str, Any]] = []
        for at in types_list:
            type_disabled = global_disabled | {
                str(s).strip() for s in (getattr(at, "disabled_skills", None) or []) if str(s).strip()
            }
            combined_skills = list(global_skills) + list(getattr(at, "skills", None) or [])
            resolved_skills: list[Any] = []
            seen_keys: set[str] = set()
            for sk in combined_skills:
                entry = resolve_skill_entry(sk, base_dir=base_dir, skills_dir=skills_dir)
                if entry is None:
                    s = str(sk or "").strip()
                    if s and s not in type_disabled and s not in seen_keys:
                        seen_keys.add(s)
                        resolved_skills.append(s)
                    continue
                key, text, is_custom = entry
                if key in type_disabled or Path(key).stem in type_disabled or key in seen_keys:
                    continue
                seen_keys.add(key)
                if is_custom:
                    resolved_skills.append({"name": key, "content": text})
                else:
                    resolved_skills.append(key)

            role_prompt = resolve_role_prompt(agent_type=at, prompts_cfg=prompts_cfg, base_dir=base_dir)
            type_base = str(getattr(at, "base_system_prompt", "") or "").strip() or custom_base
            type_append = resolve_append_prompt(
                prompts_cfg=prompts_cfg,
                base_dir=base_dir,
                extra_text=str(getattr(at, "append_system_prompt", "") or ""),
            ) or resolved_append

            out.append(
                {
                    "id": at.id,
                    "name": at.name,
                    "description": at.description,
                    "system_prompt": role_prompt,
                    "tools": list(at.tools or []),
                    "skills": resolved_skills,
                    "replace_base_prompt": bool(getattr(at, "replace_base_prompt", False)),
                    "disabled_skills": sorted(type_disabled),
                    "base_system_prompt": type_base,
                    "append_system_prompt": type_append,
                    "available_skills": [s for s in synced_available_skills if s["name"] not in type_disabled],
                }
            )
        return out

    def _verify_llm_or_raise(self) -> None:
        """Fail fast at startup if no LLM API key is configured or the LLM endpoint cannot be reached."""
        if self.llm is None or (hasattr(self.llm, "has_live_api_key") and not self.llm.has_live_api_key()):
            msg = (
                "erebor-orchestrator: ERROR — no [llm] api_key configured in orchestrator.toml. "
                "Set a valid api_key before starting the orchestrator."
            )
            console(msg)
            log.error(msg)
            raise RuntimeError(msg)
        if hasattr(self.llm, "ping"):
            timeout = min(15.0, max(5.0, float(getattr(self.cfg.llm, "timeout", 60.0)) / 4.0))
            try:
                self.llm.ping(timeout=timeout)
                console(f"erebor-orchestrator: LLM verified at {self.cfg.llm.base_url} ({self.cfg.llm.model})")
                log.info("orchestrator LLM verified at %s (%s)", self.cfg.llm.base_url, self.cfg.llm.model)
            except Exception as exc:  # noqa: BLE001
                msg = (
                    f"erebor-orchestrator: ERROR — cannot talk to LLM at {self.cfg.llm.base_url} "
                    f"(model={self.cfg.llm.model}): {type(exc).__name__}: {exc}"
                )
                console(msg)
                log.error(msg)
                raise RuntimeError(msg) from exc
        for label, client_obj, role_cfg in (
            ("Verifier LLM", self.verifier_llm, getattr(self.cfg, "verifier_llm", None)),
            ("Planner LLM", self.planner_llm, getattr(self.cfg, "planner_llm", None)),
        ):
            if client_obj is not None and role_cfg is not None and hasattr(client_obj, "ping"):
                r_timeout = min(15.0, max(5.0, float(getattr(role_cfg, "timeout", 60.0)) / 4.0))
                try:
                    client_obj.ping(timeout=r_timeout)
                    console(f"erebor-orchestrator: {label} verified at {role_cfg.base_url} ({role_cfg.model})")
                    log.info("orchestrator %s verified at %s (%s)", label.lower(), role_cfg.base_url, role_cfg.model)
                except Exception as exc:  # noqa: BLE001
                    section = "[verifier.llm]" if label.startswith("Verifier") else "[planner.llm]"
                    msg = (
                        f"erebor-orchestrator: ERROR — cannot talk to {section} at {role_cfg.base_url} "
                        f"(model={role_cfg.model}): {type(exc).__name__}: {exc}"
                    )
                    console(msg)
                    log.error(msg)
                    raise RuntimeError(msg) from exc

    async def run_forever(self) -> None:
        self._verify_llm_or_raise()
        console(f"erebor-orchestrator connecting to daemon at {self.url}")
        console("if this hangs here, the daemon isn't reachable or your endpoints don't match.")
        async with EreborClient(self.url, api_key=self.api_key).connect() as c:
            reg = _loads(
                await c.tool(
                    "register_agent",
                    agent_type="orchestrator",
                    name="orchestrator",
                    workdir=self.workdir,
                    hostname=socket.gethostname(),
                    agent_uid=self.agent_uid,
                    pid=os.getpid(),
                )
            ) or {}
            if self.cfg.max_requeues is None and "max_requeues" in reg:
                self.cfg.max_requeues = int(reg["max_requeues"])
            if isinstance(reg.get("budget"), dict):
                b = reg["budget"]
                self.budget.caps = BudgetConfig(
                    max_tokens=int(b.get("max_tokens") or 0),
                    max_money=float(b.get("max_money") or 0.0),
                )
            if isinstance(reg.get("pricing"), dict):
                self.budget.merge_pricing(reg["pricing"])
            serialized_types = self._serialize_agent_types()
            if serialized_types:
                await c.tool("set_agent_types", agent_types=serialized_types)
                console(f"published {len(serialized_types)} agent type definition(s) to daemon")
                log.info("published %s agent type definition(s) to daemon", len(serialized_types))
            from .config import serialize_llm_by_difficulty, serialize_tools

            serialized_tools = serialize_tools(getattr(self.cfg, "tools", None))
            await c.tool("set_tool_configs", tools=serialized_tools)
            if serialized_tools:
                console(f"published {len(serialized_tools)} tool definition(s) to daemon ({sorted(serialized_tools)})")
                log.info("published %s tool definition(s) to daemon: %s", len(serialized_tools), sorted(serialized_tools))
            serialized_llms = serialize_llm_by_difficulty(getattr(self.cfg, "llm_by_difficulty", None))
            await c.tool("set_agent_llm_configs", configs=serialized_llms)
            if serialized_llms:
                summary = {k: v.get("model") for k, v in serialized_llms.items()}
                console(f"published per-difficulty worker LLM config(s) to daemon ({summary})")
                log.info("published per-difficulty worker LLM config(s) to daemon: %s", summary)
            console(f"connected to daemon at {self.url} [uid={self.agent_uid[:8]} workdir={self.workdir}]")
            log.info("orchestrator connected to daemon at %s", self.url)
            recovery = _loads(await c.tool("requeue_running_tasks", force=self.reset_running)) or {}
            pushed = recovery.get("count", 0)
            if pushed:
                mode = "forced reset" if self.reset_running else "reclaimed expired leases"
                console(f"fresh start ({mode}): pushed {pushed} running task(s) back to queued")
                log.info("fresh start (%s): pushed %s running task(s) back to queued", mode, pushed)
            await self._hb(c, "connected", "orchestrator connected")
            try:
                while not self._stop:
                    try:
                        await self._tick(c, background_verify=True)
                        if not getattr(self, "_paused", False):
                            await self._hb(c, "active", "orchestrator running")  # liveness pulse (deduped in the store)
                    except Exception as exc:  # noqa: BLE001
                        console(f"tick error: {type(exc).__name__}: {exc}")
                        await self._hb(c, "error", f"tick error: {type(exc).__name__}", str(exc)[:300])
                        log.warning("orchestrator tick error: %s", exc)
                    await asyncio.sleep(self.poll)
            finally:
                await self._cancel_in_flight_verifications()