"""Queue view and task/run mutation endpoints."""
from __future__ import annotations

from urllib.parse import urlencode

from fastapi import APIRouter, Form, HTTPException
from fastapi.responses import HTMLResponse, RedirectResponse

from ..context import DashboardContext
from ..rendering import (
    DIFF_ORDER,
    _agent_chip,
    _base_html,
    _diff_pill,
    _empty_row,
    _end_html,
    _escape,
    _pill,
    _safe_next,
)


def build_queue_router(ctx: DashboardContext) -> APIRouter:
    router = APIRouter()
    store = ctx.store
    budget = ctx.budget

    @router.get("/", response_class=HTMLResponse)
    def index(
        state: str = "",
        difficulty: str = "",
        agent_type: str = "",
        q: str = "",
        ready_only: bool = False,
        blocked_only: bool = False,
        sort: str = "",
        order: str = "asc",
    ) -> str:
        stale_completed = {t.id for t in store.get_completed_unverified(older_than_seconds=60)}
        ready = {t.id for t in store.ready_queued()}
        all_tasks = store.get_tasks()
        tasks = all_tasks
        if state:
            tasks = [t for t in tasks if t.state == state]
        if difficulty in ("easy", "medium", "hard"):
            tasks = [t for t in tasks if (t.difficulty or "medium") == difficulty]
        if agent_type:
            tasks = [t for t in tasks if (t.required_agent_type or "") == agent_type]
        q_norm = q.strip().lower()
        if q_norm:
            tasks = [
                t for t in tasks
                if q_norm in (t.title or "").lower()
                or q_norm in (t.description or "").lower()
                or q_norm in f"#{t.id}"
            ]
        if state == "queued":
            if ready_only:
                tasks = [t for t in tasks if t.id in ready]
            elif blocked_only:
                tasks = [t for t in tasks if t.id not in ready]
        keys = {
            "state": lambda t: t.state,
            "agent": lambda t: t.required_agent_type or "",
            "difficulty": lambda t: DIFF_ORDER.get(t.difficulty or "medium", 1),
            "completed": lambda t: (t.updated_at or "") if t.state in ("completed", "verified", "failed") else "",
            "id": lambda t: t.id,
        }
        if sort in keys:
            tasks = sorted(tasks, key=keys[sort], reverse=(order == "desc"))
        counts = {
            "queued": sum(1 for t in all_tasks if t.state == "queued"),
            "waiting": sum(1 for t in all_tasks if t.state == "queued" and t.id in ready),
            "verified": sum(1 for t in all_tasks if t.state == "verified"),
            "running": sum(1 for t in all_tasks if t.state == "running"),
            "completed": sum(1 for t in all_tasks if t.state == "completed"),
            "failed": sum(1 for t in all_tasks if t.state == "failed"),
            "removed": sum(1 for t in all_tasks if t.state == "removed"),
            "blocked": sum(1 for t in all_tasks if t.state == "queued" and t.id not in ready),
        }

        by_id = {t.id: t for t in all_tasks}
        unsat = {
            t.id
            for t in tasks
            if t.state == "queued" and t.id not in ready and store.unsatisfiable(t.id)
        }

        def _state_cell(t) -> str:
            if t.state == "queued" and t.id not in ready:
                if t.id in unsat:
                    return "<span class='pill bad'>queued<br/>(never runs)</span>"
                return "<span class='pill bad'>queued<br/>(blocked)</span>"
            return _pill(t.state)

        def _blocked_by(t) -> str:
            if t.state != "queued" or t.id in ready:
                return "-"
            parents = [by_id.get(p) for p in store.get_dependencies(t.id)]
            blockers = [p for p in parents if p is None or p.state != "verified"]
            if not blockers:
                return "-"
            pieces = []
            for b in blockers:
                if b is None:
                    pieces.append("<span class='dim'>missing parent</span>")
                else:
                    pieces.append(f"<a href='/task/{b.id}'>#{b.id} {_escape(b.title)}</a> {_pill(b.state)}")
            return "<br>".join(pieces)

        def _completed_cell(t) -> str:
            if t.state not in ("completed", "verified", "failed"):
                return "-"
            raw = str(t.updated_at or "").strip()
            if not raw:
                return "-"
            short = raw[:19].replace("T", " ")
            return f"<code title='{_escape(raw)}' style='white-space:nowrap'>{_escape(short)}</code>"

        rows = "".join(
            f"<tr><td>{t.id}</td><td><a href='/task/{t.id}' style='font-weight:600'>{_escape(t.title)}</a>"
            f"{' <span class=&quot;pill bad&quot;>(awaiting verification)</span>' if t.id in stale_completed else ''}</td>"
            f"<td><div class='sw-desc-clamp' title='{_escape(t.description)}'>{_escape(t.description)}</div></td>"
            f"<td>{_agent_chip(t.required_agent_type)}</td>"
            f"<td>{_diff_pill(t.difficulty)}</td>"
            f"<td>{_state_cell(t)}</td>"
            f"<td>{_blocked_by(t)}</td>"
            f"<td>{t.requeue_count}</td>"
            f"<td>{_completed_cell(t)}</td>"
            f"<td><form class='sw-form' method='post' action='/end' "
            f"onsubmit=\"return confirm('Remove task #{t.id}? This marks it as removed.')\">"
            f"<input type='hidden' name='id' value='{t.id}'>"
            f"<button class='sw-btn sw-btn-danger'>End</button></form></td></tr>"
            for t in tasks
        ) or _empty_row(10)
        states = sorted({t.state for t in all_tasks})
        opts = "".join(
            f"<option value='{s}'{' selected' if s == state else ''}>{s}</option>" for s in states
        )
        sel = f"<select name='state'><option value=''>all</option>{opts}</select>"
        seen_agents = sorted({t.required_agent_type for t in all_tasks if t.required_agent_type})
        agent_filter_opts = "".join(
            f"<option value='{_escape(at)}'{' selected' if at == agent_type else ''}>{_escape(at)}</option>"
            for at in seen_agents
        )
        agent_sel = f"<select name='agent_type'><option value=''>all</option>{agent_filter_opts}</select>"
        sort_opts = {
            "": "(none)",
            "state": "State",
            "agent": "Agent type",
            "difficulty": "Difficulty",
            "completed": "Completed",
            "id": "ID",
        }
        sort_sel = "".join(
            f"<option value='{k}'{' selected' if k == sort else ''}>{v}</option>"
            for k, v in sort_opts.items()
        )
        order_sel = "".join(
            f"<option value='{o}'{' selected' if o == order else ''}>{label}</option>"
            for o, label in (("asc", "Ascending"), ("desc", "Descending"))
        )
        diff_opts = "".join(
            f"<option value='{d}'{' selected' if d == difficulty else ''}>{d}</option>"
            for d in ("easy", "medium", "hard")
        )
        diff_sel = f"<select name='difficulty'><option value=''>all</option>{diff_opts}</select>"
        has_filters = any((state, difficulty, agent_type, q.strip(), ready_only, blocked_only, sort))
        clear_link = " <a href='/' class='sw-btn'>Clear</a>" if has_filters else ""
        filter_form = (
            f"<form class='sw-fields' method='get' action='/'>"
            f"<input type='search' name='q' value='{_escape(q)}' placeholder='Search #id, title, desc...' style='min-width:170px'> "
            f"<label>State:</label>{sel} "
            f"<label>Agent:</label>{agent_sel} "
            f"<label>Difficulty:</label>{diff_sel} "
            f"<label>Sort:</label><select name='sort'>{sort_sel}</select> "
            f"<select name='order'>{order_sel}</select> "
            f"<button class='sw-btn'>Apply</button>{clear_link}</form>"
        )
        current_filter = (
            "all" if not state and not difficulty and not agent_type and not q.strip()
            else "ready" if state == "queued" and ready_only
            else "blocked" if state == "queued" and blocked_only
            else "inqueue" if state == "queued"
            else "awaiting" if state == "completed"
            else state
        )

        def _qs(**kw):
            qs = {k: v for k, v in kw.items() if v}
            if sort in keys:
                qs["sort"] = sort
            if order != "asc":
                qs["order"] = order
            if kw:
                if agent_type and "agent_type" not in qs:
                    qs["agent_type"] = agent_type
                if q.strip() and "q" not in qs:
                    qs["q"] = q.strip()
            return ("/?" + urlencode(qs)) if qs else "/"

        stat_defs = [
            ("all", "All", {}, len(all_tasks), "ok", "All tasks in the database across every state."),
            ("inqueue", "In queue", {"state": "queued"}, counts["queued"], "ok", "All queued tasks waiting to be worked (includes both Ready and Blocked tasks)."),
            ("ready", "Ready", {"state": "queued", "ready_only": 1}, counts["waiting"], "ok", "Queued tasks whose parent dependencies are all verified and can be claimed immediately by an idle agent."),
            ("blocked", "Blocked", {"state": "queued", "blocked_only": 1}, counts["blocked"], "bad", "Queued tasks waiting on one or more parent dependency tasks to be verified before they can run."),
            ("running", "Running", {"state": "running"}, counts["running"], "ok", "Tasks currently claimed and being executed by an active worker agent."),
            ("awaiting", "Awaiting verification", {"state": "completed"}, counts["completed"], "bad", "Tasks completed by an agent and waiting for the orchestrator to verify their results."),
            ("verified", "Verified", {"state": "verified"}, counts["verified"], "ok", "Tasks whose results passed orchestrator verification, are indexed in ChromaDB, and contribute to the final report."),
            ("failed", "Failed", {"state": "failed"}, counts["failed"], "bad", "Terminal state for tasks that exhausted max_requeues (and were superseded by rewrite sub-tasks) or are permanently blocked."),
            ("removed", "Removed", {"state": "removed"}, counts["removed"], "", "Tasks manually ended from the dashboard or rejected by the orchestrator."),
        ]
        stat_cells = "".join(
            f"<a class='sw-stat{(' active' if key == current_filter else '')}' href='{_qs(**kw)}'"
            f" title='{_escape(desc)}' data-tooltip='{_escape(desc)}'>"
            f"<span class='sw-stat-label'>{label}</span><span class='sw-stat-value {cls}'>{n}</span></a>"
            for key, label, kw, n, cls, desc in stat_defs
        )
        active_tasks = [t for t in all_tasks if t.state != "removed"]
        diff_total = len(active_tasks)
        diff_counts = {
            d: sum(1 for t in active_tasks if (t.difficulty or "medium") == d)
            for d in ("easy", "medium", "hard")
        }
        diff_defs = [
            ("easy", "Easy", "ok", "Routine lookups, schemas, helpers, and atomic sub-tasks (target 50-60%)."),
            ("medium", "Medium", "warn", "Multi-baseline scripts, sweeps, moderate derivations, and audits (target 20-30%)."),
            ("hard", "Hard", "bad", "Core novel proofs, multi-mechanism algorithms, and escalated retries (target 10-20%)."),
        ]
        diff_cells = "".join(
            f"<a class='sw-stat{(' active' if difficulty == d else '')}' href='{_qs(difficulty=d)}'"
            f" title='{_escape(desc)}' data-tooltip='{_escape(desc)}'>"
            f"<span class='sw-stat-label'>{label}</span>"
            f"<span class='sw-stat-value {cls}'>{diff_counts[d]}"
            f"<span class='sw-stat-pct'>({(100 * diff_counts[d] // diff_total) if diff_total else 0}%)</span></span></a>"
            for d, label, cls, desc in diff_defs
        )
        rs_top = store.get_run()
        non_rem = max(1, len(active_tasks))
        pct_v = 100.0 * counts["verified"] / non_rem
        pct_r = 100.0 * counts["running"] / non_rem
        pct_c = 100.0 * counts["completed"] / non_rem
        pct_q = 100.0 * counts["queued"] / non_rem
        pct_f = 100.0 * counts["failed"] / non_rem
        pulse = "<span class='sw-pulse'></span>" if rs_top.status == "running" else ""
        q_preview = (rs_top.question or "No active research question").strip()
        q_short = (q_preview[:150] + "...") if len(q_preview) > 150 else q_preview
        run_banner = (
            f"<div class='sw-banner'>"
            f"<div style='display:flex; justify-content:space-between; align-items:center; gap:.75rem; flex-wrap:wrap'>"
            f"<div style='min-width:0; flex:1'>{pulse}{_pill(rs_top.status)} "
            f"<span style='font-weight:600; margin-left:.35rem' title='{_escape(q_preview)}'>{_escape(q_short)}</span></div>"
            f"<div style='display:flex; gap:1rem; font-size:.84rem; color:var(--muted); white-space:nowrap'>"
            f"<span><b style='color:var(--ok)'>{pct_v:.0f}%</b> verified ({counts['verified']}/{len(active_tasks)})</span>"
            f"<span>Spend: <b style='color:var(--ink)'>${budget.cost:.4f}</b></span>"
            f"</div></div>"
            f"<div class='sw-pbar' title='Verified {counts['verified']} | Running {counts['running']} | Awaiting {counts['completed']} | Queued {counts['queued']} | Failed {counts['failed']}'>"
            f"<div class='sw-pbar-seg seg-verified' style='width:{pct_v:.2f}%'></div>"
            f"<div class='sw-pbar-seg seg-running' style='width:{pct_r:.2f}%'></div>"
            f"<div class='sw-pbar-seg seg-completed' style='width:{pct_c:.2f}%'></div>"
            f"<div class='sw-pbar-seg seg-queued' style='width:{pct_q:.2f}%'></div>"
            f"<div class='sw-pbar-seg seg-failed' style='width:{pct_f:.2f}%'></div>"
            f"</div></div>"
        )
        configured_types = [str(at.get("id")) for at in (store.get_agent_types() or []) if isinstance(at, dict) and at.get("id")]
        agent_type_choices = configured_types or ["research", "planner", "code", "reviewer", "extraction", "editor", "synthesis"]
        agent_type_opts = "".join(
            f"<option value='{_escape(at)}'>{_escape(at)}</option>" for at in agent_type_choices
        )
        steering_banner = ""
        if rs_top.awaiting_steering and rs_top.status == "running":
            steering_banner = (
                "<div class='sw-card' style='border-left:4px solid var(--warn); display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:.75rem'>"
                "<div><span class='pill state-completed'>Awaiting Steering</span> "
                "<b>All current tasks finished, but the orchestrator judged more work may be needed.</b></div>"
                "<div class='sw-fields'>"
                "<form class='sw-fields' method='post' action='/expand-tasks'>"
                "<input type='hidden' name='next' value='/'>"
                "<label>Generate</label><input type='number' name='count' value='5' min='1' max='50' style='width:68px'>"
                "<button class='sw-btn sw-btn-primary'>Generate tasks</button></form>"
                "<form class='sw-form' method='post' action='/publish-report'><button class='sw-btn'>Publish report</button></form>"
                "</div></div>"
            )
        can_start = rs_top.status == "paused" or (rs_top.status == "idle" and bool((rs_top.question or "").strip()))
        can_pause = rs_top.status == "running"
        can_stop = rs_top.status in ("running", "paused")
        start_title = (
            "Resume the paused run"
            if rs_top.status == "paused"
            else "Start the run using the configured question"
            if rs_top.status == "idle" and (rs_top.question or "").strip()
            else "No configured question to start"
            if rs_top.status == "idle"
            else f"Cannot start while run is {rs_top.status}"
        )
        pause_title = (
            "Soft-pause: stop new task claims while active tasks finish and completed tasks continue verifying"
            if can_pause
            else f"Cannot pause while run is {rs_top.status}"
        )
        stop_title = (
            "End the run (stops task claiming and orchestration)"
            if can_stop
            else f"Run is already {rs_top.status}"
        )
        ctrl_hint = (
            "Soft pause active: running tasks finish and completed tasks still verify; new claims and task generation are held."
            if rs_top.status == "paused"
            else "Run is active. Pause holds new claims; Stop ends the run."
            if rs_top.status == "running"
            else "Ready to start with the configured question."
            if can_start
            else "Run is idle with no question set yet."
            if rs_top.status == "idle"
            else f"Run finished ({rs_top.status})."
        )
        controls_panel = (
            f"<aside class='sw-sidebar sw-sidebar-right'>"
            f"<div class='sw-ctrl-card'>"
            f"<div style='display:flex; align-items:center; justify-content:space-between; gap:.5rem'>"
            f"<h3 style='margin:0'>Controls</h3>{_pill(rs_top.status)}"
            f"</div>"
            f"<div class='sw-ctrl-stack'>"
            f"<form method='post' action='/run/start'>"
            f"<input type='hidden' name='next' value='/'>"
            f"<button class='sw-btn sw-btn-ok sw-ctrl-btn' title='{_escape(start_title)}'{'' if can_start else ' disabled'}>&#9654; Start</button>"
            f"</form>"
            f"<form method='post' action='/run/pause'>"
            f"<input type='hidden' name='next' value='/'>"
            f"<button class='sw-btn sw-btn-warn sw-ctrl-btn' title='{_escape(pause_title)}'{'' if can_pause else ' disabled'}>&#9208; Pause</button>"
            f"</form>"
            f"<form method='post' action='/run/stop' onsubmit=\"return confirm('Stop this run? Workers and the orchestrator will stop and the run will be marked ended.');\">"
            f"<input type='hidden' name='next' value='/'>"
            f"<button class='sw-btn sw-btn-danger sw-ctrl-btn' title='{_escape(stop_title)}'{'' if can_stop else ' disabled'}>&#9209; Stop</button>"
            f"</form>"
            + (
                "<form method='post' action='/publish-report' style='margin-top:.25rem; padding-top:.55rem; border-top:1px solid var(--border)'>"
                "<button class='sw-btn sw-btn-primary sw-ctrl-btn' title='Compile and publish the final report from verified tasks now'>Publish Report</button>"
                "</form>"
                if rs_top.status != "answered"
                else ""
            )
            + f"</div>"
            f"<div class='sw-ctrl-hint'>{_escape(ctrl_hint)}</div>"
            f"</div>"
            f"</aside>"
        )
        return _base_html("queue") + (
            f"{run_banner}{steering_banner}"
            f"<div class='sw-layout'>"
            f"<aside class='sw-sidebar'>"
            f"<h3 style='margin-top:0'>Queue summary</h3>{stat_cells}"
            f"<h3 style='margin-top:1.1rem'>Difficulty</h3>{diff_cells}"
            f"</aside>"
            f"<div class='sw-content'>"
            f"<div class='sw-card' style='display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:.75rem'>"
            f"<h1 style='margin:0'>Queue <small>({len(tasks)} shown)</small></h1>"
            f"{filter_form}</div>"
            f"<details class='sw-card sw-drawer'><summary>+ Propose Task</summary>"
            f"<form class='sw-fields' method='post' action='/add-task'>"
            f"<input name='title' placeholder='Title' required> "
            f"<input name='description' size='40' placeholder='Description' required> "
            f"<select name='agent_type'><option value=''>Agent type (auto)</option>{agent_type_opts}</select> "
            f"<select name='difficulty'><option value='easy'>easy</option>"
            f"<option value='medium' selected>medium</option><option value='hard'>hard</option></select> "
            f"<button class='sw-btn sw-btn-primary'>Propose</button>"
            f"</form></details>"
            f"<div class='sw-table-wrap'><table><thead><tr><th>ID</th><th>Title</th><th>Desc</th>"
            f"<th>Agent</th><th>Difficulty</th><th>State</th><th>Blocked by</th><th>Requeues</th><th>Completed (UTC)</th><th>End</th></tr></thead>"
            f"<tbody>{rows}</tbody></table></div>"
            f"</div>"
            f"{controls_panel}"
            f"</div>"
        ) + _end_html()

    @router.get("/run")
    def run_redirect() -> RedirectResponse:
        return RedirectResponse("/", status_code=303)

    @router.post("/expand-tasks")
    def expand_tasks(count: int = Form(5), next: str = Form("/")) -> RedirectResponse:
        store.request_expansion(count)
        return RedirectResponse(_safe_next(next), status_code=303)

    @router.post("/set-priority")
    def set_priority(id: int = Form(...), priority: int = Form(0), next: str = Form("/")) -> RedirectResponse:
        store.set_priority(id, priority)
        return RedirectResponse(_safe_next(next), status_code=303)

    @router.post("/edit-desc")
    def edit_desc(id: int = Form(...), description: str = Form(...), next: str = Form("/")) -> RedirectResponse:
        store.set_description(id, description)
        return RedirectResponse(_safe_next(next), status_code=303)

    @router.post("/set-state")
    def set_state(id: int = Form(...), state: str = Form(...)) -> RedirectResponse:
        try:
            store.transition(id, state)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return RedirectResponse("/", status_code=303)

    @router.post("/requeue")
    def requeue(id: int = Form(...), next: str = Form("/")) -> RedirectResponse:
        ctx.requeue_task(id)
        return RedirectResponse(_safe_next(next), status_code=303)

    @router.post("/add-task")
    def add_task(title: str = Form(...), description: str = Form(...), agent_type: str = Form(""), priority: int = Form(0), difficulty: str = Form("medium")) -> RedirectResponse:
        store.add_task(title, description, agent_type or None, priority, "proposed", "dashboard", difficulty=difficulty)
        return RedirectResponse("/", status_code=303)

    @router.post("/run/start")
    def run_start(next: str = Form("/")) -> RedirectResponse:
        store.resume_or_start_run()
        return RedirectResponse(_safe_next(next), status_code=303)

    @router.post("/run/pause")
    def run_pause(next: str = Form("/")) -> RedirectResponse:
        store.pause_run()
        return RedirectResponse(_safe_next(next), status_code=303)

    @router.post("/run/stop")
    def run_stop(next: str = Form("/")) -> RedirectResponse:
        rs = store.get_run()
        if rs.status in ("running", "paused"):
            rs.status = "ended"
            store.set_run(rs)
        return RedirectResponse(_safe_next(next), status_code=303)

    @router.post("/end")
    def end(id: int | None = Form(None)) -> RedirectResponse:
        if id is not None:
            t = store.get_task(id)
            if t and t.state != "removed":
                try:
                    store.transition(id, "removed", actor="dashboard", detail="ended from dashboard")
                except ValueError:
                    pass
            return RedirectResponse("/", status_code=303)
        rs = store.get_run()
        rs.status = "ended"
        store.set_run(rs)
        return RedirectResponse("/", status_code=303)

    return router
