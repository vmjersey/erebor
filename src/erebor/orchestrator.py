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
    OrchestratorConfig,
    escalate_difficulty,
    max_difficulty,
    normalize_difficulty,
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
        self.poll = float(poll_interval if poll_interval is not None else getattr(cfg, "poll_interval", 1.0))
        conc = max_concurrent_judgements if max_concurrent_judgements is not None else getattr(cfg, "max_concurrent_judgements", 4)
        self.max_concurrent_judgements = max(1, int(conc))
        self._judge_sem = asyncio.Semaphore(self.max_concurrent_judgements)
        caps = getattr(cfg, "budget", None) or BudgetConfig()
        self.budget = Budget(caps=caps, pricing=cfg.pricing)
        self.usage = UsageReporter(self.url)
        self.budget.on_record = self.usage.push
        self.llm = LLMClient(cfg.llm, self.budget) if cfg.llm.api_key else None
        self._stop = False
        self._seen_completed: set[int] = set()
        self._seen_proposed: set[int] = set()
        self._given_up: set[int] = set()
        self._decomposed_question = ""
        self.question = ""
        self._warned_no_agents = False
        self._completion_asked = False
        self._expansion_stopped = False
        self._last_early_stop_verified = 0
        self._last_tick = ""
        self._last_tick_ts = 0.0
        self._announced_question = ""
        self._warned_skip = False
        self.workdir = normalize_workdir()
        self.agent_uid = self._load_or_create_identity()

    def _identity_path(self) -> str:
        return os.path.join(self.workdir, ".erebor_orchestrator_id")

    def _load_or_create_identity(self) -> str:
        """Persist a UUID in the run directory so the orchestrator keeps the same agent id
        (and daemon row) across restarts."""
        return load_or_create_uid(self.workdir, ".erebor_orchestrator_id")

    def stop(self) -> None:
        self._stop = True
        self.usage.stop()

    # ------------------------------------------------ judging helpers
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

    def _judge_timeout(self) -> float:
        """Hard deadline for a single orchestrator LLM judgement call.

        Keeps a slow/hung model from wedging the whole (single-threaded) tick loop for the
        full configured timeout + retries; a judgement that exceeds this fails fast and is
        retried through the normal paths instead of blocking every other task for minutes.
        """
        configured = float(self.cfg.llm.timeout or 300.0)
        return min(configured, 120.0)

    async def _judge(self, fn: Callable[[], Any]) -> Any:
        """Run a sync LLM judgement `fn` on a worker thread under a hard deadline and concurrency cap.

        The OpenAI client, Budget counters, and UsageReporter are all safe to touch from worker
        threads, so this bounds both concurrency and wall-clock time; a hang raises
        asyncio.TimeoutError for the caller to handle.
        """
        async with self._judge_sem:
            return await asyncio.wait_for(asyncio.to_thread(fn), timeout=self._judge_timeout())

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
            answer = await self._judge(
                lambda: llm.chat(
                    [
                        {"role": "system", "content": APPROVE_SYSTEM},
                        {"role": "user", "content": prompt},
                    ]
                )
            )
            return answer.strip().upper().startswith("APPROVE")
        return True

    @staticmethod
    def _parse_verdict(answer: str) -> tuple[str, str]:
        """Parse a judge reply like 'INCOMPLETE: reason' into a (verdict, reason) pair.

        The verdict token is the first word (case-insensitive); everything after the
        colon is the human-readable reason (used to explain why to the next agent).
        Also handles `<think>...</think>` blocks or markdown formatting around the token.
        """
        raw = re.sub(r"<think>.*?</think>", "", answer or "", flags=re.DOTALL | re.IGNORECASE).strip()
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
        try:
            data = _loads(await c.tool("query_graph", query=(query or "")[:120], limit=limit)) or {}
            nodes = data.get("nodes") or []
            if not nodes and query:
                data = _loads(await c.tool("query_graph", query="", limit=limit)) or {}
                nodes = data.get("nodes") or []
        except Exception:  # noqa: BLE001 - KG lookup must never block orchestration
            return ""
        if not nodes:
            return ""
        lines: list[str] = []
        for n in nodes[:limit]:
            kind = n.get("kind") or "Entity"
            name = n.get("name") or ""
            summ = (n.get("summary") or "")[:160]
            rels = [
                f"{e.get('relation')}->{e.get('target')}"
                for e in (n.get("outgoing") or [])[:3]
                if e.get("target")
            ]
            rel_txt = f" [{'; '.join(rels)}]" if rels else ""
            lines.append(f"- [{kind}] {name}: {summ}{rel_txt}")
        return "\n".join(lines)[:1800]

    async def _verify(self, task: dict, kg_context: str = "") -> tuple[str, str]:
        """Judge a completed task. Returns (verdict, message) where verdict in verified|requeue|newtask."""
        result = task.get("result") or ""
        if len(result.strip()) < 20:
            return ("requeue", "result is empty/too short; requeue")
        if not self.llm:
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
        llm = self.llm
        answer = ""
        for _ in range(2):
            try:
                answer = await self._judge(
                    lambda: llm.chat(
                        [
                            {"role": "system", "content": VERIFY_SYSTEM},
                            {
                                "role": "user",
                                "content": (
                                    f"AGENT TYPE: {atype} (attempt #{attempt})\n"
                                    f"DESCRIPTION:\n{task['description']}\n\n"
                                    f"RESULT:\n{shown}{exec_block}{kg_block}"
                                ),
                            },
                        ]
                    )
                )
            except asyncio.TimeoutError:
                # A hung judge (slow/degraded endpoint) must not wedge the loop: retry via the
                # normal requeue path so a persistent failure eventually hits max_requeues.
                return ("requeue", f"verification timed out after {self._judge_timeout():.0f}s; retry")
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

    async def _verify_completed_tasks(self, c: EreborClient, tasks: list) -> None:
        candidates = [t for t in tasks if t["state"] == "completed" and t["id"] not in self._seen_completed]
        if not candidates:
            return
        full_tasks: list[tuple[dict, str]] = []
        for t in candidates:
            tf = await self._full(c, t["id"]) or t  # lean list -> full result/description for judging
            kg_ctx = await self._kg_context_for(c, query=tf.get("title") or "", limit=10)
            full_tasks.append((tf, kg_ctx))
            await self._hb(c, "verifying", f"verifying task #{tf['id']}", tf["title"])
            await self._act(
                c, tf["id"], "verify_start",
                f"verifying via {self.cfg.llm.model} (timeout {self._judge_timeout():.0f}s; can take minutes)",
            )

        async def _run_one(tf: dict, kg_ctx: str) -> tuple[dict, tuple[str, str] | None, Exception | None, float]:
            t0 = time.time()
            try:
                res = await self._call_compat(self._verify, tf, kg_ctx)
                return tf, res, None, time.time() - t0
            except Exception as exc:  # noqa: BLE001
                return tf, None, exc, time.time() - t0

        outcomes = await asyncio.gather(*(_run_one(tf, kg_ctx) for tf, kg_ctx in full_tasks))

        for t, res, err, elapsed in outcomes:
            if err is not None or res is None:
                console(f"verify #{t['id']}: error {type(err).__name__}: {err} (retrying next tick)")
                await self._hb(c, "error", f"verify error on task #{t['id']}: {type(err).__name__}", str(err)[:200])
                log.warning("verify error on task %s: %s (will retry)", t["id"], err)
                continue
            verdict, note = res
            await self._act(
                c, t["id"], "verify_done",
                f"judged {verdict} in {elapsed:.1f}s: {note[:180]}",
            )
            console(f"verify #{t['id']}: {verdict} ({note})")
            self._seen_completed.add(t["id"])  # only mark handled after a successful judgement
            if verdict == "verified":
                await c.tool("verify_task", task_id=t["id"])
                await c.tool("add_verdict", task_id=t["id"], decision="verified", note=note)
                await self._act(c, t["id"], "verify", "verified by orchestrator", note)
                log.info("verified task %s (%s)", t["id"], note)
            else:
                # A verification failure: both INCORRECT ('requeue') and INCOMPLETE
                # ('newtask') count toward the requeue cap. The first N-1 failures requeue
                # the SAME task with a clarified description; on INCOMPLETE ('newtask'),
                # seed_resume=True preserves the partial result in resume_context so the
                # next agent continues rather than starting from scratch.
                n = int(t.get("requeue_count", 0) or 0)
                max_requeues = self._max_requeues()
                if max_requeues and n >= max_requeues:
                    await c.tool("fail_task", task_id=t["id"])
                    await c.tool("add_verdict", task_id=t["id"], decision="failed", note=f"failed verification {n + 1} times (max {max_requeues} requeues); gave up: {note}")
                    await self._act(c, t["id"], "verify", f"gave up after {n} requeues (max {max_requeues}); replacing task", note)
                    log.warning("gave up on task %s after %s requeues (max %s); replacing", t["id"], n, max_requeues)
                    await self._replace_failed_task(c, t)
                else:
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
        _detailed, digest = await self._findings_digest(c, tasks)
        done = await self._call_compat(self._decide_complete, digest)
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

    async def _tick(self, c: EreborClient) -> None:
        tasks = _loads(await c.resource("erebor://tasks")) or []
        run = _loads(await c.resource("erebor://run")) or {}
        self.question = run.get("question", self.question)

        # Keep _seen_proposed / _seen_completed bounded to tasks still in those states,
        # so an externally requeued task is verified again when it completes.
        self._seen_proposed &= {t["id"] for t in tasks if t["state"] == "proposed"}
        self._seen_completed &= {t["id"] for t in tasks if t["state"] == "completed"}
        self._given_up &= {t["id"] for t in tasks if t["state"] == "failed"}

        self._log_tick_summary(run, tasks)
        if await self._check_stop_or_budget(c, run):
            return

        await self._reclaim_expired_leases(c, tasks)

        if run.get("status") == "paused":
            self._paused = True
            await self._verify_completed_tasks(c, tasks)
            await self._hb(c, "paused", "run is paused (verifying completed tasks)")
            return
        self._paused = False

        # 0. Create work: decompose the question into sub-tasks when idle
        await self._create_work(c, run)

        # 1. Vet proposed
        await self._vet_proposed_tasks(c, tasks)

        # 2. Verify completed
        await self._verify_completed_tasks(c, tasks)

        # 3. Failure handling
        await self._handle_failed_tasks(c, tasks)

        # 4. Completion / final report
        await self._check_completion(c, run, tasks)

        # 5. Show agents that can work the queue (agents launch independently via `erebor agent`)
        await self._check_agent_availability(c, tasks)

    # ------------------------------------------------ create work
    _ALLOWED_AGENT_TYPES = {"research", "code", "planner", "reviewer", "synthesis", "extraction", "editor"}

    def _effective_agent_types(self) -> set[str]:
        """Return allowed agent type IDs from orchestrator.toml [[agent_types]] (or built-in defaults)."""
        types_list = getattr(self.cfg, "agent_types", None) or self.agent_types or []
        custom = {str(t.id).strip().lower() for t in types_list if getattr(t, "id", "").strip()}
        return custom if custom else set(self._ALLOWED_AGENT_TYPES)

    def _configured_roles_block(self) -> str:
        """Render the actual configured [[agent_types]] (excluding synthesis) for decompose/expand prompts."""
        types_list = getattr(self.cfg, "agent_types", None) or self.agent_types or []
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
        tok = (tok or "").strip().lower()
        pool = allowed if allowed is not None else Orchestrator._ALLOWED_AGENT_TYPES
        return tok if tok in pool else "research"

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

    async def _maybe_early_stop(self, c: EreborClient, tasks: list, ceiling: int) -> bool:
        """Check whether verified findings already sufficiently answer the research question.

        When `allow_early_stop` is enabled and a real LLM is configured, periodically asks
        `_decide_complete` once a meaningful verified foundation exists (and every 5 newly
        verified tasks thereafter) so the orchestrator can halt further DAG expansion early
        instead of always growing to `max_decomposition_tasks`.
        """
        if not getattr(self.cfg, "allow_early_stop", True) or not self.llm:
            return False
        verified_count = sum(1 for t in tasks if t.get("state") == "verified")
        min_verified = max(8, min(15, ceiling // 3)) if ceiling else 8
        if verified_count < min_verified:
            return False
        if verified_count - self._last_early_stop_verified < 5:
            return False
        self._last_early_stop_verified = verified_count
        _ver, digest = await self._findings_digest(c, tasks)
        kg_ctx = await self._kg_context_for(c, query="", limit=15)
        combined = f"{digest}\n\nCanonical Knowledge Graph:\n{kg_ctx}" if kg_ctx else digest
        if await self._decide_complete(combined):
            self._expansion_stopped = True
            msg = f"early-stop: research question sufficiently answered ({verified_count} verified tasks); halting further DAG expansion"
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
            if await self._maybe_early_stop(c, tasks, ceiling):
                return
            per_call = max(1, int(self.cfg.max_decomposition_per_call or 15))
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
        for t in tasks:
            if t.get("state") != "removed":
                diff_counts[normalize_difficulty(t.get("difficulty"))] += 1
        kg_ctx = await self._kg_context_for(c, query=target.get("title") or "", limit=15)
        raw_items = await self._call_compat(self._expand_topic, target, per_call, existing_titles, diff_counts, kg_ctx)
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

    async def _expand_topic(
        self,
        topic: dict,
        per_call: int,
        existing_titles: list[str] | None = None,
        difficulty_counts: dict[str, int] | None = None,
        kg_context: str = "",
    ) -> list[tuple[str, str, str, set[int], str]]:
        if not self.llm:
            return []
        llm = self.llm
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
        lines.append(f"Produce up to {per_call} dependent sub-tasks in the required format.")
        answer = await self._judge(
            lambda: llm.chat(
                [
                    {"role": "system", "content": EXPAND_SYSTEM},
                    {"role": "user", "content": "\n".join(lines)},
                ]
            )
        )
        if getattr(llm, "last_from_reasoning", False):
            return []
        return self._parse_decomposition(answer, allowed_types=self._effective_agent_types())[:per_call]

    @staticmethod
    def _rewrite_batch_refs(desc: str, created: list[int | None]) -> str:
        """Replace 1-based intra-batch `#k` references in `desc` with their created task IDs."""
        if not desc or not created:
            return desc

        def _sub(m: re.Match) -> str:
            k = int(m.group(1))
            if 1 <= k <= len(created) and created[k - 1] is not None:
                return f"#{created[k - 1]}"
            return m.group(0)

        return re.sub(r"#(\d+)\b", _sub, desc)

    @staticmethod
    def _format_batch_mix(raw_items: list, adjusted_items: list) -> str:
        """Summarize easy/medium/hard counts and how many items the difficulty curve adjusted."""
        counts = {"easy": 0, "medium": 0, "hard": 0}
        adjusted = 0
        for raw, adj in zip(raw_items, adjusted_items):
            r_diff = Orchestrator._unpack_item(raw)[4]
            a_diff = Orchestrator._unpack_item(adj)[4]
            counts[a_diff] = counts.get(a_diff, 0) + 1
            if r_diff != a_diff:
                adjusted += 1
        base = f"easy={counts['easy']}, medium={counts['medium']}, hard={counts['hard']}"
        return f"{base}; curve_adjusted={adjusted}" if adjusted else base

    @staticmethod
    def _unpack_item(item: tuple) -> tuple[str, str, str, set[int], str]:
        """Unpack either a 4-tuple (title, desc, atype, refs) or 5-tuple (..., difficulty)."""
        if len(item) >= 5:
            return item[0], item[1], item[2], item[3], normalize_difficulty(item[4])
        return item[0], item[1], item[2], item[3], DEFAULT_DIFFICULTY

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

    async def _create_batch(self, c: EreborClient, items: list, parent: int | None) -> None:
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

    async def _decompose_question(self, question: str) -> list[tuple[str, str, str, set[int], str]]:
        """Return a list of (title, description, agent_type, depends_on_refs, difficulty) sub-tasks."""
        if self.llm:
            llm = self.llm
            tgt = self.cfg.difficulty_target or {"easy": 55, "medium": 30, "hard": 15}
            ceiling = int(self.cfg.max_decomposition_tasks or 0)
            per_call = max(1, int(self.cfg.max_decomposition_per_call or 15))
            if ceiling > 0:
                per_call = min(per_call, ceiling)
            plan_scope = f"all {ceiling} planned tasks" if ceiling > 0 else "the full plan"
            roles_block = self._configured_roles_block()
            roles_part = f"\n{roles_block}\n" if roles_block else "\n"
            answer = await self._judge(
                lambda: llm.chat(
                    [
                        {"role": "system", "content": DECOMPOSE_SYSTEM},
                        {
                            "role": "user",
                            "content": (
                                f"Research question: {question}\n"
                                f"Batch size: emit up to {per_call} atomic sub-tasks (aim for ~{per_call} distinct "
                                "tasks across the stages proportionally)."
                                f"{roles_part}"
                                "Initial wave guidance: make root (`depends_on: #0`) tasks `easy` foundational "
                                "building blocks (avoid labeling `depends_on: #0` root tasks as `hard`). "
                                f"Deeper expansion waves will ramp up so {plan_scope} converges to the configured "
                                f"target mix: ~{tgt.get('easy', 55)}% easy, "
                                f"~{tgt.get('medium', 30)}% medium, ~{tgt.get('hard', 15)}% hard overall."
                            ),
                        },
                    ]
                )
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
        """Extract positive 1-based `#k` and `#a-#b` sibling references from `text`."""
        refs: set[int] = set()
        for a, b in re.findall(r"#(\d+)\s*[-–—]\s*#?(\d+)", text):
            lo, hi = int(a), int(b)
            if 1 <= lo <= hi <= 1000:
                refs.update(range(lo, hi + 1))
        for x in re.findall(r"#(\d+)\b", text):
            val = int(x)
            if val > 0:
                refs.add(val)
        return refs

    _CODE_EXEC_RE = re.compile(
        r"\b(?:"
        r"unit[- ]?tests?|pytest|sympy|numpy|scipy|pandas|matplotlib|scikit-learn|"
        r"simulat(?:e|ion|ed|ing|or)|benchmark(?:s|ing)?|grid[- ]?sweep|monte[- ]?carlo|"
        r"numerical\s+verif\w*|empirical\s+verif\w*|ks[- ]?test|p[- ]?value|"
        r"python\s+script|execute\s+the\s+script|run\s+the\s+(?:script|simulation|experiment|test)"
        r")\b|\b[A-Za-z0-9_]+\.py\b",
        re.IGNORECASE,
    )

    @staticmethod
    def _needs_code_execution(title: str, desc: str) -> bool:
        """True when a task clearly requires running Python code / empirical validation."""
        return bool(Orchestrator._CODE_EXEC_RE.search(f"{title} {desc}"))

    @staticmethod
    def _parse_decomposition(answer: str, allowed_types: set[str] | None = None) -> list[tuple[str, str, str, set[int], str]]:
        out: list[tuple[str, str, str, set[int], str]] = []
        cleaned_answer = re.sub(r"<think>.*?</think>", "", answer or "", flags=re.DOTALL | re.IGNORECASE)
        for raw in cleaned_answer.splitlines():
            line = raw.strip().lstrip("-•*0123456789.)")
            if not line:
                continue
            refs: set[int] = set()
            m = re.search(r"depends_on\s*:\s*#?(?:[0-9][0-9#,\s\-–—]*|k\b)", line, re.IGNORECASE)
            if m:
                refs = Orchestrator._extract_refs(m.group(0))
                line = line[: m.start()].rstrip().rstrip("|").rstrip()
            parts = [p.strip() for p in line.split("|") if p.strip()]
            if len(parts) < 3:
                continue
            raw_type = parts[0].strip("*_` ")
            if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_\-]{1,24}", raw_type):
                continue
            second_tok = parts[1].strip("*_` ").lower()
            if second_tok in ("difficulty", "<difficulty>", "[difficulty]"):
                continue
            if len(parts) >= 4 and second_tok in TASK_DIFFICULTIES:
                difficulty = second_tok
                title = parts[2]
                desc = " | ".join(parts[3:]) or title
            else:
                difficulty = DEFAULT_DIFFICULTY
                title = parts[1]
                desc = " | ".join(parts[2:]) or title
            if title.strip().upper() in ("TITLE", "<TITLE>", "[TITLE]") or desc.strip().lower() in ("description", "desc", "<description>"):
                continue
            atype = Orchestrator._map_agent_type(raw_type, allowed=allowed_types)
            pool = allowed_types if allowed_types is not None else Orchestrator._ALLOWED_AGENT_TYPES
            if (
                atype in ("research", "extraction", "reviewer", "editor")
                and "code" in pool
                and Orchestrator._needs_code_execution(title, desc)
            ):
                atype = "code"
            refs |= Orchestrator._extract_refs(desc)
            if not refs and out and (atype in ("extraction", "reviewer", "editor") or "parent output" in desc.lower()):
                refs = set(range(1, len(out) + 1))
            out.append((title[:120], desc[:500], atype, refs, difficulty))
        return out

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
        depth = int(t.get("followup_depth", 0) or 0)
        max_depth = int(self.cfg.max_followup_depth or 0)
        if max_depth and depth >= max_depth:
            console(f"rewrite skipped for #{t['id']} (follow-up depth {depth} >= {max_depth})")
            log.warning("rewrite skipped for task %s at follow-up depth %s", t["id"], depth)
            return

        t = await self._full(c, t["id"]) or t  # full description for the rewrite prompt
        reasons = await self._failure_reasons(c, t["id"])
        items = self._rewrite_task(t, reasons)
        if inspect.isawaitable(items):
            items = await items
        if not items:
            items = self._fallback_rewrite(t, reasons)
        if not items:
            return
        await self._create_rewrites(c, t, items)
        console(f"rewrote failed task #{t['id']} into {len(items)} replacement task(s)")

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

    async def _rewrite_task(self, t: dict, reasons: list[str]) -> list[tuple[str, str, str, set[int]]]:
        """Ask the LLM to clarify or split the failed task. Returns parsed sub-tasks."""
        if not self.llm:
            return []
        llm = self.llm
        reasons_text = "\n".join(f"- {r[:200]}" for r in reasons) or "(no prior failure notes)"
        try:
            answer = await self._judge(
                lambda: llm.chat(
                    [
                        {"role": "system", "content": REWRITE_SYSTEM},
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
        if not self.llm:
            return True
        llm = self.llm
        body = f"Question: {self.question}\n"
        if findings:
            body += f"\nVerified findings:\n{findings}\n\n"
        body += "Is the body of verified findings enough to answer? Reply YES or NO."
        answer = await self._judge(
            lambda: llm.chat(
                [{"role": "system", "content": DECIDE_COMPLETE_SYSTEM},
                 {"role": "user", "content": body}]
            )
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
                        [{"role": "system", "content": REPORT_INTRO_SYSTEM},
                         {"role": "user", "content": prompt}]
                    )
                )
            except Exception as exc:  # noqa: BLE001
                log.warning("report intro LLM call failed: %s", exc)
        return self.question or ""

    def _serialize_agent_types(self) -> list[dict[str, Any]]:
        """Serialize [[agent_types]] from orchestrator.toml (embedding custom skill file contents for remote workers)."""
        from pathlib import Path
        from .skills import BUILTIN_SKILLS

        types_list = getattr(self.cfg, "agent_types", None) or self.agent_types or []
        base_dir = getattr(self.cfg, "config_dir", "") or self.workdir
        out: list[dict[str, Any]] = []
        for at in types_list:
            resolved_skills: list[Any] = []
            for sk in getattr(at, "skills", None) or []:
                if isinstance(sk, dict):
                    resolved_skills.append(sk)
                    continue
                s = str(sk or "").strip()
                if not s:
                    continue
                if s in BUILTIN_SKILLS:
                    resolved_skills.append(s)
                    continue
                cand = Path(s) if Path(s).is_absolute() else (Path(base_dir) / s)
                if cand.is_file():
                    text = cand.read_text(encoding="utf-8", errors="replace").strip()
                    if text:
                        resolved_skills.append({"name": s, "content": text})
                        continue
                resolved_skills.append(s)
            out.append(
                {
                    "id": at.id,
                    "name": at.name,
                    "description": at.description,
                    "system_prompt": at.system_prompt,
                    "tools": list(at.tools or []),
                    "skills": resolved_skills,
                }
            )
        return out

    async def run_forever(self) -> None:
        console(f"erebor-orchestrator connecting to daemon at {self.url}")
        console("if this hangs here, the daemon isn't reachable or your endpoints don't match.")
        async with EreborClient(self.url).connect() as c:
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
                for m, rates in reg["pricing"].items():
                    if isinstance(rates, dict) and m not in self.budget.pricing:
                        self.budget.pricing[str(m)] = (float(rates.get("input", 0.0)), float(rates.get("output", 0.0)))
            serialized_types = self._serialize_agent_types()
            if serialized_types:
                await c.tool("set_agent_types", agent_types=serialized_types)
                console(f"published {len(serialized_types)} agent type definition(s) to daemon")
                log.info("published %s agent type definition(s) to daemon", len(serialized_types))
            console(f"connected to daemon at {self.url} [uid={self.agent_uid[:8]} workdir={self.workdir}]")
            log.info("orchestrator connected to daemon at %s", self.url)
            recovery = _loads(await c.tool("requeue_running_tasks", force=self.reset_running)) or {}
            pushed = recovery.get("count", 0)
            if pushed:
                mode = "forced reset" if self.reset_running else "reclaimed expired leases"
                console(f"fresh start ({mode}): pushed {pushed} running task(s) back to queued")
                log.info("fresh start (%s): pushed %s running task(s) back to queued", mode, pushed)
            await self._hb(c, "connected", "orchestrator connected")
            while not self._stop:
                try:
                    await self._tick(c)
                    if not getattr(self, "_paused", False):
                        await self._hb(c, "active", "orchestrator running")  # liveness pulse (deduped in the store)
                except Exception as exc:  # noqa: BLE001
                    console(f"tick error: {type(exc).__name__}: {exc}")
                    await self._hb(c, "error", f"tick error: {type(exc).__name__}", str(exc)[:300])
                    log.warning("orchestrator tick error: %s", exc)
                await asyncio.sleep(self.poll)