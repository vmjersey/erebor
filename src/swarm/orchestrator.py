"""Orchestrator: an MCP client process that continuously vets, verifies, and creates work.

It only manages the queue. It reacts to `proposed` and `completed` tasks, checks for
duplication via the vector store, handles failures, decides when the run is finished, and
publishes the final report. Agents are launched independently via `swarm agent`.
"""
from __future__ import annotations

import asyncio
import inspect
import json
import os
import socket
import time
import uuid
from typing import Any, Callable

from .client import SwarmClient, _loads, UsageReporter
from .config import AgentType, SwarmConfig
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

log = get_logger()

# Only re-print the (unchanged) per-tick status line at most this often; it is otherwise
# printed only when the queue-state summary actually changes, so the console/log isn't a
# one-line-per-second wall.
_LIVENESS_SECONDS = 30.0


class Orchestrator:
    def __init__(
        self,
        cfg: SwarmConfig,
        agent_types: list[AgentType] | None = None,
        poll_interval: float = 1.0,
    ) -> None:
        self.cfg = cfg
        self.agent_types = agent_types or []
        self.url = f"http://{cfg.mcp.host}:{cfg.mcp.port}/mcp"
        self.poll = poll_interval
        self.budget = Budget(caps=cfg.budget, pricing=cfg.pricing)
        self.usage = UsageReporter(self.url)
        self.budget.on_record = self.usage.push
        self.llm = LLMClient(cfg.llm, self.budget) if cfg.llm.api_key else None
        self._stop = False
        self._seen_completed: set[int] = set()
        self._seen_proposed: set[int] = set()
        self._decomposed_question = ""
        self.question = ""
        self._warned_no_agents = False
        self._completion_asked = False
        self._last_tick = ""
        self._last_tick_ts = 0.0
        self._announced_question = ""
        self._warned_skip = False
        self.workdir = str(os.getcwd()).rstrip(os.sep) or os.sep
        self.agent_uid = self._load_or_create_identity()

    def _identity_path(self) -> str:
        return os.path.join(self.workdir, ".swarm_orchestrator_id")

    def _load_or_create_identity(self) -> str:
        """Persist a UUID in the run directory so the orchestrator keeps the same agent id
        (and daemon row) across restarts."""
        path = self._identity_path()
        try:
            if os.path.exists(path):
                existing = open(path, encoding="utf-8").read().strip()
                if existing:
                    return existing
            fresh = str(uuid.uuid4())
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(fresh)
            return fresh
        except Exception:  # noqa: BLE001
            return str(uuid.uuid4())

    def stop(self) -> None:
        self._stop = True
        self.usage.stop()

    # ------------------------------------------------ judging helpers
    async def _hb(self, c: SwarmClient, status: str, message: str, detail: str = "") -> None:
        """Report orchestrator liveness + current action (best-effort)."""
        try:
            await c.tool("orchestrator_heartbeat", uid=self.agent_uid, status=status, message=message, detail=detail)
        except Exception:  # noqa: BLE001
            pass

    async def _act(self, c: SwarmClient, task_id: int, stage: str, message: str, detail: str = "") -> None:
        """Record an orchestrator action on the task's live activity timeline."""
        try:
            await c.tool("report_activity", task_id=task_id, stage=stage, message=message, detail=detail)
        except Exception:  # noqa: BLE001
            pass

    async def _full(self, c: SwarmClient, task_id: int) -> dict:
        """Fetch a single task's FULL payload from the daemon.

        `swarm://tasks` now ships a lean view (no `result`/`resume_context` bodies, capped
        descriptions) so a large queue stays under the MCP SSE size limit. Anywhere the
        orchestrator needs a task's full description/result (vet, verify, follow-up seeding,
        expansion, rewrite, report) it fetches the detail on demand via this helper.
        """
        info = _loads(await c.tool("get_task_detail", task_id=task_id)) or {}
        return info.get("task") or {}

    def _judge_timeout(self) -> float:
        """Hard deadline for a single orchestrator LLM judgement call.

        Keeps a slow/hung model from wedging the whole (single-threaded) tick loop for the
        full configured timeout + retries; a judgement that exceeds this fails fast and is
        retried through the normal paths instead of blocking every other task for minutes.
        """
        configured = float(self.cfg.llm.timeout or 300.0)
        return min(configured, 120.0)

    async def _judge(self, fn: Callable[[], Any]) -> Any:
        """Run a sync LLM judgement `fn` on a worker thread under a hard deadline.

        The OpenAI client, Budget counters, and UsageReporter are all safe to touch from a
        single worker thread, so this just adds a time-box without changing the blocking
        character of the call; a hang raises asyncio.TimeoutError for the caller to handle.
        """
        return await asyncio.wait_for(asyncio.to_thread(fn), timeout=self._judge_timeout())

    async def _approve(self, task: dict) -> bool:
        """Vet a proposed task; returns True to queue it, False to reject."""
        if not task.get("description") or len(str(task["description"]).strip()) < 10:
            return False
        if self.llm:
            llm = self.llm
            answer = await self._judge(
                lambda: llm.chat(
                    [
                        {"role": "system", "content": APPROVE_SYSTEM},
                        {"role": "user", "content": f"Does this sub-task fit a coherent research plan?\n{task['description']}"},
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
        """
        text = (answer or "").strip()
        if not text:
            return ("", "")
        verdict = text.split(":", 1)[0].strip().upper()
        reason = text.split(":", 1)[1].strip() if ":" in text else ""
        if verdict.startswith("INCOMPLETE"):
            return ("newtask", reason or "result incomplete; a follow-up task is needed")
        if verdict.startswith("INCORRECT"):
            return ("requeue", reason or "result incorrect; requeue with clarified description")
        if verdict.startswith("VERIFIED"):
            return ("verified", reason or "ok")
        return ("", text)

    @staticmethod
    def _result_snippet(result: str, limit: int = 16000) -> str:
        """Return `result` for the judge, keeping both the head and the tail so a long
        answer's closing/main block (which is exactly what's most often on the line) is
        never cut off. Blindly taking the first N chars hides the end of long results and
        caused complete answers to be misjudged as incomplete/truncated."""
        result = result or ""
        if len(result) <= limit:
            return result
        tail = max(limit // 4, 1)
        return result[: limit - tail] + "\n......[truncated; see tail below]......\n" + result[-tail:]

    async def _verify(self, task: dict) -> tuple[str, str]:
        """Judge a completed task. Returns (verdict, message) where verdict in verified|requeue|newtask."""
        result = task.get("result") or ""
        if len(result.strip()) < 20:
            return ("requeue", "result is empty/too short; requeue")
        if not self.llm:
            return ("verified", "ok")
        shown = self._result_snippet(result, 8000)
        llm = self.llm
        try:
            answer = await self._judge(
                lambda: llm.chat(
                    [
                        {"role": "system", "content": VERIFY_SYSTEM},
                        {"role": "user", "content": f"DESCRIPTION:\n{task['description']}\n\nRESULT:\n{shown}"},
                    ]
                )
            )
        except asyncio.TimeoutError:
            # A hung judge (slow/degraded endpoint) must not wedge the loop: retry via the
            # normal requeue path so a persistent failure eventually hits max_requeues.
            return ("requeue", f"verification timed out after {self._judge_timeout():.0f}s; retry")
        verdict, reason = self._parse_verdict(answer)
        if not verdict:
            # unparseable judge output: fall back to a conservative requeue
            return ("requeue", (answer or "unparseable judge output")[:120])
        return (verdict, reason)

    async def _tick(self, c: SwarmClient) -> None:
        tasks = _loads(await c.resource("swarm://tasks")) or []
        run = _loads(await c.resource("swarm://run")) or {}
        self.question = run.get("question", self.question)

        # Keep _seen_proposed / _seen_completed bounded to tasks still in those states,
        # so an externally requeued task is verified again when it completes.
        self._seen_proposed &= {t["id"] for t in tasks if t["state"] == "proposed"}
        self._seen_completed &= {t["id"] for t in tasks if t["state"] == "completed"}

        counts = {}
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

        # End conditions
        if run.get("status") in ("answered", "ended", "budget_exhausted"):
            console(f"run is {run.get('status')!r}; orchestrator winding down (set api_key in agent.toml for real research)")
            log.info("run is %s; orchestrator winding down", run.get("status"))
            self._stop = True
            return
        exhausted = self.budget.exhausted()
        if not exhausted and (self.cfg.budget.max_tokens or self.cfg.budget.max_money):
            usage = _loads(await c.resource("swarm://usage")) or {}
            tot_tok = int(usage.get("tokens_in", 0) or 0) + int(usage.get("tokens_out", 0) or 0)
            tot_cost = float(usage.get("cost", 0.0) or 0.0)
            if (self.cfg.budget.max_tokens and tot_tok >= self.cfg.budget.max_tokens) or (
                self.cfg.budget.max_money and tot_cost >= self.cfg.budget.max_money
            ):
                exhausted = "budget_exhausted"
        if exhausted:
            await c.tool("end_swarm", reason=exhausted)
            return

        # 0. Create work: decompose the question into sub-tasks when idle
        await self._create_work(c, run)

        # 1. Vet proposed
        for t in tasks:
            if t["state"] == "proposed" and t["id"] not in self._seen_proposed:
                try:
                    tf = await self._full(c, t["id"]) or t
                    approve = await self._approve(tf)
                except Exception as exc:  # noqa: BLE001
                    console(f"vet #{t['id']}: error {type(exc).__name__}: {exc} (retrying next tick)")
                    continue
                self._seen_proposed.add(t["id"])  # only mark handled after success
                if approve:
                    await c.tool("approve_task", task_id=t["id"])
                    await self._act(c, t["id"], "vet", "approved by orchestrator", t["title"])
                    console(f"vet: approved #{t['id']} '{t['title']}'")
                    log.info("approved task %s", t["id"])
                else:
                    await c.tool("reject_task", task_id=t["id"])
                    await self._act(c, t["id"], "vet", "rejected by orchestrator", t["title"])
                    console(f"vet: rejected #{t['id']} '{t['title']}'")
                    log.info("rejected task %s", t["id"])

        # 2. Verify completed
        for t in tasks:
            if t["state"] == "completed" and t["id"] not in self._seen_completed:
                try:
                    t = await self._full(c, t["id"]) or t  # lean list -> full result/description for judging
                    await self._hb(c, "verifying", f"verifying task #{t['id']}", t["title"])
                    t0 = time.time()
                    await self._act(
                        c, t["id"], "verify_start",
                        f"verifying via {self.cfg.llm.model} (timeout {self._judge_timeout():.0f}s; can take minutes)",
                    )
                    verdict, note = await self._verify(t)
                    await self._act(
                        c, t["id"], "verify_done",
                        f"judged {verdict} in {time.time()-t0:.1f}s: {note[:180]}",
                    )
                except Exception as exc:  # noqa: BLE001
                    console(f"verify #{t['id']}: error {type(exc).__name__}: {exc} (retrying next tick)")
                    await self._hb(c, "error", f"verify error on task #{t['id']}: {type(exc).__name__}", str(exc)[:200])
                    log.warning("verify error on task %s: %s (will retry)", t["id"], exc)
                    continue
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
                    # the SAME task with a clarified description; only once the task has been
                    # requeued `max_requeues` times is it marked failed (terminal) and replaced
                    # with differently-scoped rewrite task(s).
                    n = int(t.get("requeue_count", 0) or 0)
                    max_requeues = int(self.cfg.max_requeues or 0)
                    if max_requeues and n >= max_requeues:
                        # Failed verification too many times: terminal failed, never re-claimed.
                        await c.tool("fail_task", task_id=t["id"])
                        await c.tool("add_verdict", task_id=t["id"], decision="failed", note=f"failed verification {n + 1} times (max {max_requeues} requeues); gave up: {note}")
                        await self._act(c, t["id"], "verify", f"gave up after {n} requeues (max {max_requeues}); replacing task", note)
                        log.warning("gave up on task %s after %s requeues (max %s); replacing", t["id"], n, max_requeues)
                        await self._replace_failed_task(c, t)
                    else:
                        await c.tool("requeue_task", task_id=t["id"], clear_result=True, new_description=self._clarified(t, note))
                        self._seen_completed.discard(t["id"])  # it will be re-verified when completed again
                        await c.tool("add_verdict", task_id=t["id"], decision="requeued", note=note)
                        await self._act(c, t["id"], "verify", f"requeued by orchestrator (verification failure {n + 1})", note)
                        log.warning("requeued task %s (%s)", t["id"], note)

        # 3. Failure handling
        for t in tasks:
            if t["state"] == "failed":
                n = int(t.get("requeue_count", 0) or 0)
                max_requeues = int(self.cfg.max_requeues or 0)
                if t.get("followups"):
                    # A superseded original (already replaced by follow-up/rewrite sub-tasks):
                    # the replacements carry the work, so never requeue the dead original.
                    continue
                if max_requeues and n >= max_requeues:
                    # Already requeued up to the cap: give up (terminal failed), never re-claimed.
                    await self._act(c, t["id"], "verify", f"gave up on failed task #{t['id']} after {n} requeues (max {max_requeues})")
                    await c.tool("add_verdict", task_id=t["id"], decision="failed", note=f"task failed after being requeued {n} times (max {max_requeues}); gave up")
                    console(f"failure handled: gave up on #{t['id']} after {n} requeues (max {max_requeues})")
                    log.warning("gave up on failed task %s after %s requeues (max %s)", t["id"], n, max_requeues)
                    await self._replace_failed_task(c, t)
                else:
                    await c.tool("requeue_task", task_id=t["id"], clear_result=True)
                    await c.tool("add_verdict", task_id=t["id"], decision="failed", note="task failed; requeued by orchestrator")
                    await self._act(c, t["id"], "verify", "requeued failed task by orchestrator")
                    console(f"failure handled: requeued #{t['id']}")
                    log.warning("requeued failed task %s", t["id"])

        # 4. Completion / final report
        def _effectively_done(t: dict) -> bool:
            if t["state"] in ("verified", "removed", "failed", "incomplete"):
                return True
            # A queued task whose parents can never be verified (e.g. a parent was given up
            # on as incomplete) will never be claimable; count it as done so the run can
            # finish instead of hanging on a permanently-blocked task.
            if t["state"] == "queued" and t.get("unsatisfiable"):
                return True
            return False

        terminal = bool(tasks) and all(_effectively_done(t) for t in tasks)
        states = {t["state"] for t in tasks}
        if not terminal:
            self._completion_asked = False  # new active work appeared; a later terminal phase re-consults
        if terminal and run.get("status") == "running":
            # Ask the completion judge once per terminal phase, then finalize regardless.
            if not self._completion_asked:
                done = self._decide_complete()
                if inspect.isawaitable(done):
                    done = await done
                self._completion_asked = True
                console(f"all active tasks are done ({sorted(states)}); completion decision: {'done' if done else 'more work needed'}")
                log.info("completion decision for run: %s", "done" if done else "more-work-needed; will finalize next tick")
            else:
                done = True  # already asked once; auto-publish
            if done:
                report = await self._build_report(c, tasks)
                await c.tool("publish_report", markdown=report)
                for t in tasks:
                    if t["state"].endswith("verified") or t["state"] == "verified":
                        await self._act(c, t["id"], "report", "contributed to final report (orchestrator)")
                await self._hb(c, "publishing", "final report published")
                console("final report published")
                log.info("published final report")

        # 5. Show agents that can work the queue (agents launch independently via `swarm agent`)
        agents = _loads(await c.resource("swarm://agents")) or []
        runnable = [t["id"] for t in tasks if t["state"] in ("queued", "running")]
        if runnable and not agents:
            if not self._warned_no_agents:
                self._warned_no_agents = True
                console(
                    f"queue has unclaimed work (#{runnable}) but no agents are registered — "
                    f"start one with `swarm agent --config agent.toml`"
                )
        elif agents:
            self._warned_no_agents = False

    # ------------------------------------------------ create work
    _ALLOWED_AGENT_TYPES = {"research", "code", "planner", "reviewer", "synthesis", "extraction", "editor"}

    @staticmethod
    def _map_agent_type(tok: str) -> str:
        tok = (tok or "").strip().lower()
        return tok if tok in Orchestrator._ALLOWED_AGENT_TYPES else "research"

    async def _create_work(self, c: SwarmClient, run: dict) -> None:
        """Create the initial decomposition (once), then iteratively expand the tree toward
        max_decomposition_tasks. Orchestrator sub-tasks are queued directly (auto-approved)."""
        if run.get("status") != "running" or not self.question:
            return
        tasks = _loads(await c.resource("swarm://tasks")) or []
        if self._decomposed_question != self.question:
            active = [t for t in tasks if t["state"] in ("proposed", "queued", "running", "failed", "completed", "incomplete")]
            if active:
                if not self._warned_skip:
                    console(f"create-work: skipped (already {len(active)} active task(s))")
                    self._warned_skip = True
                return  # don't decompose on top of existing work
            self._warned_skip = False
            items = await self._decompose_question(self.question)
            await self._create_batch(c, items, parent=None)
            self._decomposed_question = self.question
            console(f"create-work: decomposed question into sub-tasks: {self.question}")
            log.info("decomposed question into sub-tasks: %s", self.question)
        await self._expand_work(c)

    async def _expand_work(self, c: SwarmClient) -> None:
        """Expand one under-developed node per call, growing the DAG toward max_decomposition_tasks."""
        ceiling = int(self.cfg.max_decomposition_tasks or 0)
        tasks = _loads(await c.resource("swarm://tasks")) or []
        if ceiling and len(tasks) >= ceiling:
            return
        per_call = max(1, int(self.cfg.max_decomposition_per_call or 15))
        if ceiling:
            per_call = min(per_call, ceiling - len(tasks))
        if per_call <= 0:
            return
        expandable = [
            t for t in tasks
            if not t.get("children_generated")
            and (t.get("followup_depth") or 0) < int(self.cfg.max_decomposition_depth or 10)
        ]
        if not expandable:
            return
        target = expandable[0]
        target = await self._full(c, target["id"]) or target  # full description for meaningful expansion
        items = await self._expand_topic(target, per_call)
        if not items:
            await c.tool("set_children_generated", task_id=target["id"])
            return
        await self._create_batch(c, items, parent=target["id"])
        await c.tool("set_children_generated", task_id=target["id"])
        console(f"create-work: expanded #{target['id']} '{target['title'][:40]}' into {len(items)} sub-task(s)")

    async def _expand_topic(self, topic: dict, per_call: int) -> list[tuple[str, str, str, set[int]]]:
        if not self.llm:
            return []
        llm = self.llm
        answer = await self._judge(
            lambda: llm.chat(
                [
                    {"role": "system", "content": EXPAND_SYSTEM},
                    {"role": "user", "content": (
                        f"Research question: {self.question}\n"
                        f"Topic to expand: {topic['title']}\n"
                        f"Existing description: {topic['description']}\n"
                        f"Produce up to {per_call} dependent sub-tasks in the required format."
                    )},
                ]
            )
        )
        return self._parse_decomposition(answer)[:per_call]

    async def _create_batch(self, c: SwarmClient, items: list, parent: int | None) -> None:
        """Create a batch of tasks (directly queued) and wire depends_on (intra-batch #k refs + parent)."""
        created: list[int | None] = []
        for title, desc, agent_type, refs in items:
            res = await c.tool("create_task", title=title, description=desc, required_agent_type=agent_type, priority=50)
            info = _loads(res) or {}
            created.append((info.get("task") or {}).get("id"))
        for i, (_, __, ___, refs) in enumerate(items):
            tid = created[i]
            if tid is None:
                continue
            parents = {created[k - 1] for k in refs if 1 <= k <= len(created) and k - 1 != i}
            parents.discard(None)
            if parent is not None:
                parents.add(parent)
            if parents:
                await c.tool("add_dependencies", task_id=tid, parent_ids=sorted(parents))

    async def _decompose_question(self, question: str) -> list[tuple[str, str, str, set[int]]]:
        """Return a list of (title, description, agent_type, depends_on_refs) sub-tasks."""
        if self.llm:
            llm = self.llm
            answer = await self._judge(
                lambda: llm.chat(
                    [
                        {"role": "system", "content": DECOMPOSE_SYSTEM},
                        {"role": "user", "content": f"Research question: {question}"},
                    ]
                )
            )
            parsed = self._parse_decomposition(answer)[: self.cfg.max_decomposition_per_call]
            if parsed:
                return parsed
        # heuristic fallback (no intra-batch dependencies)
        return [
            (f"Define the scope: {question}", "Restate the research question and define what an answer must cover.", "planner", set()),
            (f"Research background: {question}", "Gather background context and prior work relevant to the question.", "research", set()),
            (f"Gather evidence: {question}", "Search for concrete facts, methods, and data that bear on the question.", "research", set()),
            (f"Synthesize an answer: {question}", "Combine the gathered findings into a coherent answer to the question.", "synthesis", set()),
        ]

    @staticmethod
    def _parse_decomposition(answer: str) -> list[tuple[str, str, str, set[int]]]:
        import re

        out: list[tuple[str, str, str, set[int]]] = []
        for raw in (answer or "").splitlines():
            line = raw.strip().lstrip("-•*0123456789.)")
            if not line:
                continue
            refs: set[int] = set()
            m = re.search(r"depends_on\s*:\s*#?[0-9][0-9#,\s]*", line, re.IGNORECASE)
            if m:
                refs = {int(x) for x in re.findall(r"#?(\d+)", m.group(0))}
                line = line[: m.start()].rstrip()
            parts = [p.strip() for p in line.split("|")]
            if len(parts) < 3:
                continue
            title = parts[1]
            desc = " | ".join(parts[2:]) or title
            atype = Orchestrator._map_agent_type(parts[0])
            out.append((title[:120], desc[:500], atype, refs))
        return out

    def _clarified(self, task: dict, note: str) -> str:
        return f"{task['description']}\n[orchestrator note: {note}]"

    async def _replace_failed_task(self, c: SwarmClient, t: dict) -> None:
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

    async def _failure_reasons(self, c: SwarmClient, task_id: int) -> list[str]:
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
        return self._parse_decomposition(answer)

    def _fallback_rewrite(self, t: dict, reasons: list[str]) -> list[tuple[str, str, str, set[int]]]:
        """No-LLM fallback: one clarified task carrying the original + why it failed."""
        reasons_text = "\n".join(f"- {r[:200]}" for r in reasons) or "(no prior failure notes)"
        desc = (
            f"REPLACES failed task #{t['id']} ('{t['title']}').\n"
            f"Original description:\n{t['description']}\n\n"
            f"Why it failed:\n{reasons_text}\n\n"
            "Produce the outcome described above, addressing the noted failure reasons."
        )
        atype = Orchestrator._map_agent_type(t.get("required_agent_type") or "")
        return [(t["title"], desc, atype, set())]

    async def _create_rewrites(self, c: SwarmClient, orig: dict, items: list[tuple[str, str, str, set[int]]]) -> None:
        """Create rewrite sub-tasks (queued, followup_of=orig), wire intra-batch deps,
        then re-wire the failed task's dependents to the replacements."""
        created: list[int | None] = []
        for i, (title, desc, agent_type, _refs) in enumerate(items, start=1):
            numbered = f"{orig['id']}.{i:02d} {title}"
            body = f"REPLACES failed task #{orig['id']} ('{orig['title']}').\n{desc}"
            res = await c.tool(
                "create_task", title=numbered, description=body,
                required_agent_type=agent_type, priority=int(orig.get("priority", 0)),
                followup_of=orig["id"],
            )
            info = _loads(res) or {}
            created.append((info.get("task") or {}).get("id"))
        new_ids = [tid for tid in created if tid is not None]
        if not new_ids:
            return
        # intra-batch depends_on (#k line refs within this rewrite)
        for i, (_t, _d, _a, refs) in enumerate(items):
            tid = created[i]
            if tid is None:
                continue
            parents = {
                p
                for k in refs
                if 1 <= k <= len(created) and k - 1 != i
                for p in [created[k - 1]]
                if p is not None
            }
            if parents:
                await c.tool("add_dependencies", task_id=tid, parent_ids=sorted(parents))
        # re-wire dependents of the failed task onto the replacements
        await self._rewire_dependents(c, orig["id"], new_ids)

    async def _rewire_dependents(self, c: SwarmClient, old_task_id: int, new_ids: list[int]) -> None:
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

    async def _decide_complete(self) -> bool:
        if not self.llm:
            return True
        llm = self.llm
        answer = await self._judge(
            lambda: llm.chat(
                [{"role": "system", "content": DECIDE_COMPLETE_SYSTEM},
                 {"role": "user", "content": f"Question: {self.question}\nIs the body of verified findings enough to answer? Reply YES or NO."}]
            )
        )
        return answer.strip().upper().startswith("YES")

    async def _build_report(self, c: SwarmClient, tasks: list) -> str:
        verified = [t for t in tasks if t["state"] == "verified"]
        intro = self._report_intro()
        if inspect.isawaitable(intro):
            intro = await intro
        lines = ["# Research Report", "", intro]
        for t in sorted(verified, key=lambda x: x["priority"], reverse=True):
            tf = await self._full(c, t["id"]) or t  # full description/result for the report body
            lines.append(f"\n## {tf['title']}\n\n{tf['description']}\n\n{tf.get('result') or ''}")
        return "\n".join(lines)

    async def _report_intro(self) -> str:
        if self.llm:
            llm = self.llm
            try:
                return await self._judge(
                    lambda: llm.chat(
                        [{"role": "system", "content": REPORT_INTRO_SYSTEM},
                         {"role": "user", "content": f"Question: {self.question}. Summarize the findings."}]
                    )
                )
            except Exception as exc:  # noqa: BLE001
                log.warning("report intro LLM call failed: %s", exc)
        return self.question or ""

    async def run_forever(self) -> None:
        console(f"swarm-orchestrator connecting to daemon at {self.url}")
        console("if this hangs here, the daemon isn't reachable or your endpoints don't match.")
        async with SwarmClient(self.url).connect() as c:
            await c.tool(
                "register_agent",
                agent_type="orchestrator",
                name="orchestrator",
                workdir=self.workdir,
                hostname=socket.gethostname(),
                agent_uid=self.agent_uid,
                pid=os.getpid(),
            )
            console(f"connected to daemon at {self.url} [uid={self.agent_uid[:8]} workdir={self.workdir}]")
            log.info("orchestrator connected to daemon at %s", self.url)
            recovery = _loads(await c.tool("requeue_running_tasks")) or {}
            pushed = recovery.get("count", 0)
            if pushed:
                console(f"fresh start: pushed {pushed} running task(s) back to queued")
                log.info("fresh start: pushed %s running task(s) back to queued", pushed)
            await self._hb(c, "connected", "orchestrator connected")
            while not self._stop:
                try:
                    await self._tick(c)
                    await self._hb(c, "active", "orchestrator running")  # liveness pulse (deduped in the store)
                except Exception as exc:  # noqa: BLE001
                    console(f"tick error: {type(exc).__name__}: {exc}")
                    await self._hb(c, "error", f"tick error: {type(exc).__name__}", str(exc)[:300])
                    log.warning("orchestrator tick error: %s", exc)
                await asyncio.sleep(self.poll)