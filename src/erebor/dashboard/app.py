"""FastAPI dashboard for monitoring and user intervention, served inside the daemon process."""
from __future__ import annotations

import asyncio
import html
import json
import time
from pathlib import Path

from fastapi import FastAPI, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse, Response, StreamingResponse

from ..llm import Budget, LLMClient
from ..paper import generate_research_paper
from ..store.db import TaskStore
from ..store.vectors import VectorStore


NAV = [
    ("/", "Queue", "queue"),
    ("/agents", "Agents", "agents"),
    ("/orchestrator", "Orchestrator", "orchestrator"),
    ("/run", "Run", "run"),
    ("/report", "Report", "report"),
    ("/paper", "Paper", "paper"),
    ("/usage", "Usage", "usage"),
    ("/analytics", "Analytics", "analytics"),
]


def _base_html(current: str = "queue") -> str:
    nav_items = "".join(
        f"<a class='sw-nav' href='{href}' data-active='{'on' if key == current else ''}'>{label}</a>"
        for href, label, key in NAV
    )
    return f"""
    <!doctype html><html lang="en"><head><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>Erebor Dashboard</title>
    <link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E%3Crect width='32' height='32' rx='7' fill='%23121b28' stroke='%23d4a035' stroke-width='1.5'/%3E%3Cpolygon points='4,25 11,13 16,6 21,13 28,25' fill='%232e3d54' stroke='%23d4a035' stroke-width='1.2'/%3E%3Cpolygon points='12,25 12,19 14.5,16.5 17.5,16.5 20,19 20,25' fill='%230c121b' stroke='%23d4a035' stroke-width='1'/%3E%3Cpolygon points='16,18 18.2,21.2 16,24.2 13.8,21.2' fill='%238bd8ff'/%3E%3C/svg%3E">
    <style>
      :root{{
        --bg:#f6f7f9; --surface:#ffffff; --ink:#1c2127; --muted:#6b7480;
        --border:#e3e6ea; --accent:#118ee9; --ok:#1a7f37; --bad:#c62828; --radius:10px;
      }}
      *{{box-sizing:border-box}}
      html,body{{margin:0;padding:0}}
      body{{
        font-family:system-ui,-apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif;
        background:var(--bg); color:var(--ink); line-height:1.55; font-size:15px;
      }}
      a{{color:var(--accent); text-decoration:none}}
      a:hover{{text-decoration:underline}}
      .sw-header{{
        background:var(--surface); border-bottom:1px solid var(--border);
        padding:.9rem 1.5rem; position:sticky; top:0; z-index:10;
      }}
      .sw-header-inner{{max-width:1400px; margin:0 auto; display:flex; align-items:center; gap:1.25rem; flex-wrap:wrap}}
      .sw-brand{{font-weight:700; font-size:1.05rem; color:var(--ink); display:flex; align-items:center; gap:.5rem}}
      .sw-brand svg{{flex:none}}
      .sw-nav{{padding:.35rem .85rem; border-radius:999px; color:var(--muted); font-size:.9rem}}
      .sw-nav:hover{{text-decoration:none; color:var(--ink); background:#eef1f4}}
      .sw-nav[data-active="on"]{{background:var(--accent); color:#fff}}
      .sw-main{{max-width:none; width:100%; margin:0 auto; padding:1.5rem}}
      .sw-card{{
        background:var(--surface); border:1px solid var(--border); border-radius:var(--radius);
        padding:1.25rem 1.5rem; margin-bottom:1.25rem;
      }}
      h1{{font-size:1.5rem; margin:0 0 .35rem}}
      h2{{font-size:1.25rem; margin:0 0 .75rem}}
      h3{{font-size:1.05rem; margin:1.25rem 0 .5rem}}
      p{{margin:.35rem 0}}
      small{{color:var(--muted)}}
      table{{border-collapse:collapse; width:100%; font-size:.92rem}}
      th,td{{padding:.55rem .75rem; text-align:left; vertical-align:top; border-bottom:1px solid var(--border)}}
      th{{font-weight:600; color:var(--muted); font-size:.78rem; text-transform:uppercase; letter-spacing:.04em; background:#fafbfc}}
      tr:last-child td{{border-bottom:none}}
      tbody tr:hover td{{background:#fafcff}}
      .sw-empty{{text-align:center; color:var(--muted); padding:2rem 0; font-style:italic}}
      .pill{{display:inline-block; padding:.12rem .55rem; border-radius:999px; font-size:.8rem; font-weight:600}}
      .ok{{color:var(--ok)}} .bad{{color:var(--bad)}} .dim{{color:var(--muted); font-weight:400}}
      .pill.ok{{background:#e8f6ee}} .pill.bad{{background:#fdeaea}}
      .pill.diff-easy{{background:#e8f6ee; color:#1b7f46}}
      .pill.diff-medium{{background:#fff4db; color:#9a6700}}
      .pill.diff-hard{{background:#fdeaea; color:#b42318}}
      .sw-stat-value.warn{{color:#9a6700}}
      .sw-stat-pct{{font-size:.78rem; font-weight:500; color:var(--muted); margin-left:.2rem}}
      .sw-form{{display:inline}}
      input,select,.sw-btn{{
        font:inherit; font-size:.85rem; padding:.3rem .5rem; border:1px solid var(--border);
        border-radius:6px; background:#fff; color:var(--ink); text-decoration:none; display:inline-block;
      }}
      .sw-btn{{background:#fff; cursor:pointer}}
      .sw-btn:hover{{border-color:var(--accent); color:var(--accent)}}
      .sw-btn-primary{{background:var(--accent); border-color:var(--accent); color:#fff}}
      .sw-btn-primary:hover{{color:#fff; background:#0e7bd0}}
      .sw-table-wrap{{overflow-x:auto; border:1px solid var(--border); border-radius:var(--radius)}}
      .sw-layout{{display:flex; gap:1.5rem; align-items:flex-start}}
      .sw-sidebar{{flex:0 0 210px; position:sticky; top:78px}}
      .sw-content{{flex:1; min-width:0}}
      .sw-stat{{
        background:var(--surface); border:1px solid var(--border); border-radius:var(--radius);
        padding:.9rem 1.1rem; margin-bottom:.75rem; display:flex; align-items:baseline; justify-content:space-between; gap:.5rem;
        text-decoration:none; color:var(--ink); cursor:pointer; position:relative;
      }}
      .sw-stat:hover{{border-color:var(--accent); text-decoration:none}}
      .sw-stat.active{{border-color:var(--accent); box-shadow:0 0 0 1px var(--accent)}}
      .sw-stat[data-tooltip]::after{{
        content:attr(data-tooltip);
        position:absolute; left:calc(100% + 10px); top:50%; transform:translateY(-50%);
        width:250px; padding:.55rem .75rem; border-radius:8px;
        background:#1c2127; color:#fff; font-size:.78rem; font-weight:400; line-height:1.4;
        box-shadow:0 4px 14px rgba(0,0,0,.18);
        opacity:0; visibility:hidden; pointer-events:none;
        transition:opacity .15s ease, visibility .15s ease; z-index:30;
      }}
      .sw-stat[data-tooltip]:hover::after{{opacity:1; visibility:visible}}
      .sw-stat-label{{color:var(--muted); font-size:.82rem}}
      .sw-stat-value{{font-size:1.35rem; font-weight:700}}
      .sw-stat-value.ok{{color:var(--ok)}} .sw-stat-value.bad{{color:var(--bad)}}
      .sw-fields{{display:flex; gap:.5rem; align-items:center; flex-wrap:wrap}}
      .result{{
        background:#f7f8f9; border:1px solid var(--border); border-radius:8px;
        padding:1rem; white-space:pre-wrap; word-break:break-word; font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace; font-size:.85rem;
      }}
      .view{{max-height:420px; overflow-y:auto; padding:.75rem; border:1px solid var(--border); border-radius:8px; background:#fbfcfd}}
      .line{{padding:.35rem 0; border-bottom:1px dotted var(--border)}}
      .line:last-child{{border-bottom:none}}
      .line code{{color:var(--muted); margin-right:.5rem; font-size:.8rem}}
      button{{font:inherit}}
    </style></head><body>
    <header class="sw-header"><div class="sw-header-inner">
      <a class="sw-brand" href="/" style="text-decoration:none">
        <svg width="30" height="30" viewBox="0 0 32 32" aria-hidden="true">
          <defs>
            <linearGradient id="eb-gold" x1="0%" y1="0%" x2="0%" y2="100%">
              <stop offset="0%" stop-color="#f6d57a"/>
              <stop offset="100%" stop-color="#b8841e"/>
            </linearGradient>
            <linearGradient id="eb-gem" x1="0%" y1="0%" x2="100%" y2="100%">
              <stop offset="0%" stop-color="#ffffff"/>
              <stop offset="50%" stop-color="#bfe9ff"/>
              <stop offset="100%" stop-color="#2ea0f0"/>
            </linearGradient>
          </defs>
          <rect x="1" y="1" width="30" height="30" rx="7" fill="#121b28" stroke="url(#eb-gold)" stroke-width="1.4"/>
          <path d="M13,5.5 L14.5,3.8 L16,5.2 L17.5,3.8 L19,5.5" fill="none" stroke="url(#eb-gold)" stroke-width="1.1"/>
          <polygon points="4,25 11,13.5 16,7 21,13.5 28,25" fill="#32435c" stroke="url(#eb-gold)" stroke-width="1.1" stroke-linejoin="miter"/>
          <polygon points="16,7 21,13.5 28,25 16,25" fill="#1e293b" opacity="0.8"/>
          <polygon points="12,25 12,19.2 14.2,17 17.8,17 20,19.2 20,25" fill="#0b1018" stroke="url(#eb-gold)" stroke-width="1.1"/>
          <polygon points="16,18.2 18.2,21.2 16,24.2 13.8,21.2" fill="url(#eb-gem)"/>
          <line x1="4.5" y1="25" x2="27.5" y2="25" stroke="url(#eb-gold)" stroke-width="1.3"/>
        </svg>
        <span style="letter-spacing:.06em; font-family:Georgia,'Times New Roman',serif; font-size:1.12rem">EREBOR</span>
        <span style="font-weight:400; font-size:.82rem; color:var(--muted); letter-spacing:.02em">Dashboard</span>
      </a>
      <nav style="display:flex;gap:.25rem">{nav_items}</nav>
    </div></header>
    <main class="sw-main">
    """


def _end_html() -> str:
    return "</main></body></html>"

def _empty_row(span: int) -> str:
    return f"<tr><td colspan='{span}' class='sw-empty'>Nothing here yet</td></tr>"


def build_app(
    store: TaskStore,
    vectors: VectorStore | None,
    budget: Budget,
    artefacts_path: str = "artefacts",
    orchestrator_stale_seconds: float = 60.0,
    llm: LLMClient | None = None,
) -> FastAPI:
    app = FastAPI(title="Erebor Dashboard")

    def _escape(s: str | None) -> str:
        return html.escape(s or "")

    def _artefact_path(relpath: str) -> Path:
        return Path(artefacts_path) / relpath

    def _has_report_source(rs) -> bool:
        if rs.final_report and rs.final_report.strip():
            return True
        for p in (Path("report.md"), Path(artefacts_path) / "report.md", Path("runs/01/report.md")):
            if p.is_file():
                return True
        return bool(store.get_tasks(["verified"]))

    def _activity_line(r: dict) -> str:
        detail = _escape(r.get("detail") or "")[:200]
        extra = f" <span class='dim'>{detail}</span>" if detail else ""
        return (
            f"<div class='line'><code>{_escape(r['ts'])[11:19]}</code> "
            f"<b>{_escape(r['stage'])}</b> {_escape(r['message'])}{extra}</div>"
        )

    def _pill(state: str) -> str:
        cls = "bad" if state in ("failed", "blocked") else "ok" if state in ("completed", "verified", "running", "queued") else ""
        return f"<span class='pill {cls}'>{_escape(state)}</span>"

    def _diff_pill(difficulty: str) -> str:
        d = (difficulty or "medium").strip().lower()
        cls = f"diff-{d}" if d in ("easy", "medium", "hard") else "diff-medium"
        return f"<span class='pill {cls}'>{_escape(d)}</span>"

    _DIFF_ORDER = {"easy": 0, "medium": 1, "hard": 2}

    @app.get("/", response_class=HTMLResponse)
    def index(request: Request, state: str = "", difficulty: str = "", ready_only: bool = False, blocked_only: bool = False, sort: str = "", order: str = "asc") -> str:
        stale_completed = {t.id for t in store.get_completed_unverified(older_than_seconds=60)}
        ready = {t.id for t in store.ready_queued()}
        all_tasks = store.get_tasks()
        tasks = all_tasks
        if state:
            tasks = [t for t in tasks if t.state == state]
        if difficulty in ("easy", "medium", "hard"):
            tasks = [t for t in tasks if (t.difficulty or "medium") == difficulty]
        if state == "queued":
            if ready_only:
                tasks = [t for t in tasks if t.id in ready]
            elif blocked_only:
                tasks = [t for t in tasks if t.id not in ready]
        keys = {
            "state": lambda t: t.state,
            "agent": lambda t: t.required_agent_type or "",
            "difficulty": lambda t: _DIFF_ORDER.get(t.difficulty or "medium", 1),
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
            "incomplete": sum(1 for t in all_tasks if t.state == "incomplete"),
            "failed": sum(1 for t in all_tasks if t.state == "failed"),
            "removed": sum(1 for t in all_tasks if t.state == "removed"),
            "blocked": sum(1 for t in all_tasks if t.state == "queued" and t.id not in ready),
        }

        def _state_cell(t) -> str:
            if t.state == "queued" and t.id not in ready:
                if t.id in unsat:
                    return "<span class='pill bad'>queued<br/>(never runs)</span>"
                return "<span class='pill bad'>queued<br/>(blocked)</span>"
            return _pill(t.state)

        by_id = {t.id: t for t in all_tasks}
        unsat = {
            t.id
            for t in tasks
            if t.state == "queued" and t.id not in ready and store.unsatisfiable(t.id)
        }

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

        rows = "".join(
            f"<tr><td>{t.id}</td><td><a href='/task/{t.id}'>{_escape(t.title)}</a>"
            f"{' <span class=&quot;pill bad&quot;>(awaiting verification)</span>' if t.id in stale_completed else ''}</td>"
            f"<td>{_escape(t.description)}</td><td>{_escape(t.required_agent_type or '-')}</td>"
            f"<td>{_diff_pill(t.difficulty)}</td>"
            f"<td>{_state_cell(t)}</td>"
            f"<td>{_blocked_by(t)}</td>"
            f"<td>{t.requeue_count}</td>"
            f"<td><form class='sw-form' method='post' action='/end'><input type='hidden' name='id' value='{t.id}'>"
            f"<button class='sw-btn'>End</button></form></td></tr>"
            for t in tasks
        ) or _empty_row(9)
        states = sorted({t.state for t in all_tasks})
        opts = "".join(
            f"<option value='{s}'{' selected' if s == state else ''}>{s}</option>" for s in states
        )
        sel = f"<select name='state'><option value=''>all</option>{opts}</select>"
        sort_opts = {
            "": "(none)",
            "state": "State",
            "agent": "Agent type",
            "difficulty": "Difficulty",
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
        filter_form = (
            f"<form class='sw-fields' method='get' action='/'>"
            f"<label>State:</label>{sel} "
            f"<label>Difficulty:</label>{diff_sel} "
            f"<label>Sort by:</label><select name='sort'>{sort_sel}</select> "
            f"<label>Order:</label><select name='order'>{order_sel}</select> "
            f"<button class='sw-btn'>Apply</button></form>"
        )
        current_filter = (
            "all" if not state and not difficulty
            else "ready" if state == "queued" and ready_only
            else "blocked" if state == "queued" and blocked_only
            else "inqueue" if state == "queued"
            else state
        )

        def _qs(**kw):
            qs = {k: v for k, v in kw.items() if v}
            if sort in keys:
                qs["sort"] = sort
            if order != "asc":
                qs["order"] = order
            return ("?" + "&".join(f"{k}={v}" for k, v in qs.items())) if qs else ""

        stat_defs = [
            ("all", "All", {}, len(all_tasks), "ok", "All tasks in the database across every state."),
            ("inqueue", "In queue", {"state": "queued"}, counts["queued"], "ok", "All queued tasks waiting to be worked (includes both Ready and Blocked tasks)."),
            ("ready", "Ready", {"state": "queued", "ready_only": 1}, counts["waiting"], "ok", "Queued tasks whose parent dependencies are all verified and can be claimed immediately by an idle agent."),
            ("blocked", "Blocked", {"state": "queued", "blocked_only": 1}, counts["blocked"], "bad", "Queued tasks waiting on one or more parent dependency tasks to be verified before they can run."),
            ("running", "Running", {"state": "running"}, counts["running"], "ok", "Tasks currently claimed and being executed by an active worker agent."),
            ("awaiting", "Awaiting verification", {"state": "completed"}, counts["completed"], "bad", "Tasks completed by an agent and waiting for the orchestrator to verify their results."),
            ("verified", "Verified", {"state": "verified"}, counts["verified"], "ok", "Tasks whose results passed orchestrator verification, are indexed in ChromaDB, and contribute to the final report."),
            ("incomplete", "Incomplete", {"state": "incomplete"}, counts["incomplete"], "", "Transient marker for a completed task judged partially done while waiting to be requeued or replaced."),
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
        return _base_html("queue") + (
            f"<div class='sw-layout'>"
            f"<aside class='sw-sidebar'>"
            f"<h3 style='margin-top:0'>Queue summary</h3>{stat_cells}"
            f"<h3 style='margin-top:1.1rem'>Difficulty</h3>{diff_cells}"
            f"</aside>"
            f"<div class='sw-content'>"
            f"<div class='sw-card'><h1>Queue <small>({len(tasks)} shown)</small></h1>"
            f"{filter_form}</div>"
            f"<div class='sw-card'><h3>Add task</h3>"
            f"<form class='sw-fields' method='post' action='/add-task'>"
            f"<input name='title' placeholder='Title' required> "
            f"<input name='description' size='40' placeholder='Description' required> "
            f"<input name='agent_type' placeholder='Agent type'> "
            f"<select name='difficulty'><option value='easy'>easy</option>"
            f"<option value='medium' selected>medium</option><option value='hard'>hard</option></select> "
            f"<button class='sw-btn sw-btn-primary'>Propose</button>"
            f"</form></div>"
            f"<div class='sw-table-wrap'><table><thead><tr><th>ID</th><th>Title</th><th>Desc</th>"
            f"<th>Agent</th><th>Difficulty</th><th>State</th><th>Blocked by</th><th>Requeues</th><th>End</th></tr></thead>"
            f"<tbody>{rows}</tbody></table></div>"
            f"</div></div>"
        ) + _end_html()

    @app.get("/agents", response_class=HTMLResponse)
    def agents(request: Request) -> str:
        from datetime import datetime, timezone

        now = datetime.now(timezone.utc)
        running_by_owner: dict[str, Any] = {}
        for rt in store.get_tasks(["running"]):
            if rt.lease_owner:
                running_by_owner[rt.lease_owner] = rt

        def _current_task_cell(a) -> str:
            rt = running_by_owner.get(a.uid)
            if not rt:
                return "-"
            elapsed = ""
            if rt.updated_at:
                try:
                    secs = max(0, int((now - datetime.fromisoformat(rt.updated_at)).total_seconds()))
                    elapsed = f" <small class='dim'>({secs // 60}m{secs % 60:02d}s)</small>"
                except (TypeError, ValueError):
                    pass
            return f"<a href='/task/{rt.id}'>#{rt.id} {_escape((rt.title or '')[:42])}</a> {_diff_pill(rt.difficulty)}{elapsed}"

        all_agents = store.get_agents()
        rows = "".join(
            f"<tr><td>{a.id}</td><td>{_escape(a.uid[:8]) or '-'}</td><td>{_escape(a.name)}</td>"
            f"<td>{_escape(a.current_type or a.agent_type)}</td><td>{_current_task_cell(a)}</td>"
            f"<td><code>{_escape(a.workdir or '-')}</code></td>"
            f"<td>{_escape(a.hostname) or '-'}</td><td>{_pill(a.status)}</td><td>{a.pid or '-'}</td>"
            f"<td>{_escape((a.created_at or '')[:19]) or '-'}</td></tr>"
            for a in all_agents
        ) or _empty_row(10)
        return _base_html("agents") + (
            f"<div class='sw-card'><h1>Agents <small>({len(all_agents)})</small></h1></div>"
            f"<div class='sw-table-wrap'><table><thead>"
            f"<tr><th>ID</th><th>UID</th><th>Name</th><th>Type</th><th>Current Task</th><th>Workdir</th><th>Host</th><th>Status</th><th>PID</th><th>Created</th></tr>"
            f"</thead><tbody>{rows}</tbody></table></div>"
        ) + _end_html()

    def _orch_summary() -> dict:
        return {
            "agent": store.get_orchestrator(stale_seconds=orchestrator_stale_seconds),
            "activity": store.get_orchestrator_activity(limit=200),
            "run": {
                "status": store.get_run().status,
                "question": store.get_run().question,
            },
        }

    @app.get("/orchestrator", response_class=HTMLResponse)
    def orchestrator(request: Request) -> str:
        summary = _orch_summary()
        a = summary["agent"]
        if a is None:
            body = "<div class='sw-card'><h1>Orchestrator</h1><p class='sw-empty'>No orchestrator has registered yet.</p></div>"
            return _base_html("orchestrator") + body + _end_html()

        status = a["status"]
        pill = "<span class='pill ok'>active</span>" if status == "active" else "<span class='pill bad'>stuck</span>"
        last_seen = a["last_seen"] or "-"
        age = a.get("age_seconds", 0.0)
        ago = f"({age:.0f}s ago)" if age else ""

        def _rel(ts: str) -> str:
            try:
                from datetime import datetime, timezone

                d = datetime.fromisoformat(ts)
                secs = max(0, int((datetime.now(timezone.utc) - d).total_seconds()))
                return f"{secs}s ago"
            except Exception:
                return ts

        log_rows = "".join(
            f"<div class='line'><code>{_escape(r['ts'])[11:19]}</code> {_escape(r['message'])}"
            f"{' <span class=&quot;dim&quot;>' + _escape((r['detail'] or '')[:120]) + '</span>' if r.get('detail') else ''}</div>"
            for r in summary["activity"]
        ) or "<div class='sw-empty'>no activity yet</div>"

        agent_meta = (
            f"<p><b>PID:</b> {a.get('pid') or '-'} &nbsp; <b>Host:</b> {_escape(a.get('hostname') or '-')}"
            f" &nbsp; <b>UID:</b> {_escape((a.get('uid') or '')[:8]) or '-'}</p>"
            f"<p class='dim'>{_escape(a.get('workdir') or '')}</p>"
        )
        return _base_html("orchestrator") + (
            f"<div class='sw-card'><h1>Orchestrator {pill}</h1>"
            f"<p><b>Status:</b> {_escape(status)} {ago if age else ''}</p>"
            f"<p><b>Last heartbeat:</b> {_rel(last_seen)}</p>"
            f"<p><b>Current action:</b> {_escape(a.get('status_message') or '-')}</p>"
            f"<p><b>Run:</b> {_escape(summary['run']['status'])} &mdash; {_escape(summary['run']['question'] or '-')}</p>"
            f"{agent_meta}</div>"
            f"<div class='sw-card'><h3>Live activity log <small id='arch-live'></small></h3>"
            f"<div id='arch-log' class='view' style='max-height:480px'>{log_rows}</div></div>"
        ) + _end_html() + """
        <script>
        function esc(s) {
          return String(s||'').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;').replace(/'/g,'&#x27;');
        }
        function refresh() {
          fetch('/orchestrator/api').then(r=>r.json()).then(d=>{
            var a = d.agent;
            var tag = document.getElementById('arch-live');
            var log = document.getElementById('arch-log');
            if (!a) { if(tag) tag.textContent='(unregistered)'; return; }
            var st = a.status==='active';
            document.querySelector('h1') && (document.querySelector('h1').outerHTML =
              '<h1>Orchestrator ' + (st?'<span class="pill ok">active</span>':'<span class="pill bad">stuck</span>') + '</h1>');
            var rows = (d.activity||[]).map(function(r){
              return '<div class="line"><code>'+esc((r.ts||'').slice(11,19))+'</code> '+
                esc(r.message||'') + (r.detail?' <span class="dim">'+esc((r.detail||'').slice(0,120))+'</span>':'') + '</div>';
            }).join('') || '<div class="sw-empty">no activity yet</div>';
            if (log) log.innerHTML = rows;
            if (tag) tag.textContent = (a.status_message||'');
          });
        }
        setInterval(refresh, 5000);
        </script>
        """

    @app.get("/orchestrator/api")
    def orchestrator_api() -> Response:
        return Response(
            json.dumps(_orch_summary()),
            media_type="application/json",
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/run", response_class=HTMLResponse)
    def run(request: Request) -> str:
        rs = store.get_run()
        publish = "" if rs.status == "answered" else (
            "<form class='sw-form' method='post' action='/publish-report'><button class='sw-btn sw-btn-primary'>Publish report</button></form>"
        )
        end_run = "" if rs.status in ("answered", "ended", "budget_exhausted") else (
            " <form class='sw-form' method='post' action='/end'><button class='sw-btn'>End run</button></form>"
        )
        status = _pill(rs.status)
        report_ctl = (
            f" <a href='/report' class='sw-btn'>View report</a> <a href='/report/download' class='sw-btn'>Download report</a>"
            if rs.final_report
            else " <span class='dim'>no report yet</span>"
        )
        paper_ctl = (
            f" <a href='/paper' class='sw-btn'>View paper</a> <a href='/paper/download' class='sw-btn sw-btn-primary'>Download paper</a>"
            if rs.final_paper
            else (
                " <form class='sw-form' method='post' action='/create-paper'><button class='sw-btn sw-btn-primary'>Create research paper</button></form>"
                if _has_report_source(rs)
                else ""
            )
        )
        return _base_html("run") + (
            f"<div class='sw-card'><h1>Run {status}</h1>"
            f"<p><b>Question:</b> {_escape(rs.question or '-')}</p>"
            f"<p><b>Started:</b> {_escape(rs.started_at or '-')}</p>"
            f"<p>{publish}{end_run}{report_ctl}{paper_ctl}</p></div>"
        ) + _end_html()

    @app.post("/publish-report")
    def publish_report() -> RedirectResponse:
        store.finalize_report()
        return RedirectResponse("/run", status_code=303)

    @app.get("/usage", response_class=HTMLResponse)
    def usage(request: Request) -> str:
        c = store.get_counters()
        tin = int(c.get("tokens_in", 0))
        tout = int(c.get("tokens_out", 0))
        cost = float(c.get("cost", 0.0)) or 0.0
        per = store.get_model_usage()
        model_rows = "".join(
            f"<tr><td>{_escape(m)}</td><td>{d.get('tokens_in', 0)}</td><td>{d.get('tokens_out', 0)}</td>"
            f"<td>{d.get('cost', 0):.4f}</td></tr>"
            for m, d in sorted(per.items(), key=lambda kv: -kv[1].get("cost", 0))
        ) or _empty_row(4)
        breakdown = (
            f"<div class='sw-card'><h3>By model</h3>"
            f"<div class='sw-table-wrap'><table><thead><tr><th>Model</th><th>Tokens in</th><th>Tokens out</th><th>Cost</th></tr></thead>"
            f"<tbody>{model_rows}</tbody></table></div></div>"
            if per
            else ""
        )
        task_by_id = {t.id: t for t in store.get_tasks()}
        def _task_title(tid: int) -> str:
            t = task_by_id.get(tid)
            return getattr(t, "title", "") or ""
        by_task_rows = store.get_usage_by_task()
        task_rows = "".join(
            f"<tr><td><a href='/task/{u['task_id']}'>#{u['task_id']} {_escape(_task_title(u['task_id']))}</a></td>"
            f"<td>{u['tokens_in']}</td><td>{u['tokens_out']}</td><td>{u['cost']:.4f}</td></tr>"
            for u in by_task_rows
        ) or _empty_row(4)
        by_task = (
            f"<div class='sw-card'><h3>By task</h3>"
            f"<div class='sw-table-wrap'><table><thead><tr><th>Task</th><th>Tokens in</th><th>Tokens out</th><th>Cost</th></tr></thead>"
            f"<tbody>{task_rows}</tbody></table></div></div>"
            if by_task_rows
            else ""
        )
        return _base_html("usage") + (
            f"<div class='sw-card'><h1>Usage</h1></div>"
            f"<div class='sw-table-wrap'><table><thead><tr><th>Total tokens in</th><th>Total tokens out</th><th>Total cost</th></tr></thead>"
            f"<tbody><tr><td>{tin}</td><td>{tout}</td><td>{cost:.4f}</td></tr></tbody></table></div>"
            f"{breakdown}"
            f"{by_task}"
        ) + _end_html()

    @app.get("/analytics", response_class=HTMLResponse)
    def analytics(request: Request) -> str:
        all_tasks = store.get_tasks()
        by_task_usage = {int(u["task_id"]): u for u in store.get_usage_by_task()}
        total_tasks = len(all_tasks)
        verified_tasks = [t for t in all_tasks if t.state == "verified"]
        failed_tasks = [t for t in all_tasks if t.state == "failed"]
        first_pass = [t for t in verified_tasks if (t.requeue_count or 0) == 0]
        judged = len(verified_tasks) + len(failed_tasks)
        pass_rate = (100.0 * len(verified_tasks) / judged) if judged else 0.0
        first_pass_rate = (100.0 * len(first_pass) / len(verified_tasks)) if verified_tasks else 0.0

        productive_cost = sum(float(by_task_usage.get(t.id, {}).get("cost", 0.0)) for t in verified_tasks)
        wasted_cost = sum(float(by_task_usage.get(t.id, {}).get("cost", 0.0)) for t in failed_tasks)
        cost_per_verified = (productive_cost / len(verified_tasks)) if verified_tasks else 0.0
        avg_requeues = (sum(int(t.requeue_count or 0) for t in all_tasks) / total_tasks) if total_tasks else 0.0

        by_type: dict[str, dict] = {}
        for t in all_tasks:
            at = t.required_agent_type or "(unassigned)"
            row = by_type.setdefault(
                at, {"total": 0, "verified": 0, "first_pass": 0, "failed": 0, "requeues": 0, "cost": 0.0}
            )
            row["total"] += 1
            if t.state == "verified":
                row["verified"] += 1
                if (t.requeue_count or 0) == 0:
                    row["first_pass"] += 1
            elif t.state == "failed":
                row["failed"] += 1
            row["requeues"] += int(t.requeue_count or 0)
            row["cost"] += float(by_task_usage.get(t.id, {}).get("cost", 0.0))

        type_rows = "".join(
            f"<tr><td>{_escape(at)}</td><td>{d['total']}</td><td>{d['verified']}</td><td>{d['failed']}</td>"
            f"<td>{(100.0 * d['first_pass'] / d['verified']):.0f}%</td>"
            f"<td>{(d['requeues'] / d['total']):.2f}</td>"
            f"<td>${d['cost']:.4f}</td></tr>"
            if d["verified"]
            else f"<tr><td>{_escape(at)}</td><td>{d['total']}</td><td>{d['verified']}</td><td>{d['failed']}</td>"
            f"<td>-</td><td>{(d['requeues'] / d['total']):.2f}</td><td>${d['cost']:.4f}</td></tr>"
            for at, d in sorted(by_type.items(), key=lambda kv: (-kv[1]["total"], kv[0]))
        ) or _empty_row(7)

        by_diff: dict[str, dict] = {
            d: {"total": 0, "verified": 0, "first_pass": 0, "failed": 0, "requeues": 0, "escalated": 0, "cost": 0.0}
            for d in ("easy", "medium", "hard")
        }
        for t in all_tasks:
            if t.state == "removed":
                continue
            dkey = (t.difficulty or "medium").strip().lower()
            if dkey not in by_diff:
                dkey = "medium"
            drow = by_diff[dkey]
            drow["total"] += 1
            if t.state == "verified":
                drow["verified"] += 1
                if (t.requeue_count or 0) == 0:
                    drow["first_pass"] += 1
            elif t.state == "failed":
                drow["failed"] += 1
            rc = int(t.requeue_count or 0)
            drow["requeues"] += rc
            if rc > 0 and dkey in ("medium", "hard"):
                drow["escalated"] += 1
            drow["cost"] += float(by_task_usage.get(t.id, {}).get("cost", 0.0))

        diff_rows = "".join(
            f"<tr><td>{_diff_pill(d)}</td><td>{v['total']}</td><td>{v['verified']}</td><td>{v['failed']}</td>"
            f"<td>{(100.0 * v['first_pass'] / v['verified']):.0f}%</td>"
            f"<td>{(v['requeues'] / v['total']):.2f}</td>"
            f"<td>{v['escalated']}</td>"
            f"<td>${v['cost']:.4f}</td></tr>"
            if v["verified"]
            else f"<tr><td>{_diff_pill(d)}</td><td>{v['total']}</td><td>{v['verified']}</td><td>{v['failed']}</td>"
            f"<td>-</td><td>{(v['requeues'] / v['total']) if v['total'] else 0.0:.2f}</td>"
            f"<td>{v['escalated']}</td><td>${v['cost']:.4f}</td></tr>"
            for d, v in by_diff.items()
        )

        from datetime import datetime, timezone

        now = datetime.now(timezone.utc)
        rs = store.get_run()
        verified_per_hr = 0.0
        if rs.started_at and verified_tasks:
            try:
                hrs = max((now - datetime.fromisoformat(rs.started_at)).total_seconds() / 3600.0, 1.0 / 3600.0)
                verified_per_hr = len(verified_tasks) / hrs
            except (TypeError, ValueError):
                pass
        durations = store.get_completed_task_durations()
        avg_dur_s = (sum(durations) / len(durations)) if durations else 0.0
        avg_dur_label = f"{int(avg_dur_s // 60)}m {int(avg_dur_s % 60):02d}s" if durations else "-"

        running_tasks = [t for t in all_tasks if t.state == "running"]
        last_act_map = store.get_last_activity_map(t.id for t in running_tasks)
        slow_rows_list: list[str] = []
        for rt in running_tasks:
            ref_ts = last_act_map.get(rt.id) or rt.updated_at or ""
            try:
                idle_s = (now - datetime.fromisoformat(ref_ts)).total_seconds() if ref_ts else 0.0
                run_s = (now - datetime.fromisoformat(rt.updated_at)).total_seconds() if rt.updated_at else idle_s
            except (TypeError, ValueError):
                idle_s = run_s = 0.0
            if run_s >= 600 or idle_s >= 300:
                slow_rows_list.append(
                    f"<tr><td><a href='/task/{rt.id}'>#{rt.id} {_escape(rt.title)}</a></td>"
                    f"<td>{_escape(rt.required_agent_type or '-')}</td><td>{_diff_pill(rt.difficulty)}</td>"
                    f"<td>{int(run_s // 60)}m {int(run_s % 60):02d}s</td>"
                    f"<td>{int(idle_s // 60)}m {int(idle_s % 60):02d}s</td></tr>"
                )
        slow_card = (
            "<div class='sw-card'><h3>Slow / Potentially Stuck Tasks</h3>"
            "<div class='sw-table-wrap'><table><thead><tr>"
            "<th>Task</th><th>Agent</th><th>Difficulty</th><th>Running</th><th>Since Last Activity</th>"
            f"</tr></thead><tbody>{''.join(slow_rows_list)}</tbody></table></div></div>"
            if slow_rows_list
            else ""
        )

        issues = store.get_recent_issues(limit=20)
        issue_rows = "".join(
            f"<tr><td>{_escape((it.get('ts') or '')[:19])}</td>"
            f"<td><a href='/task/{it['task_id']}'>#{it['task_id']} {_escape((it.get('title') or '')[:45])}</a></td>"
            f"<td>{_pill(str(it.get('kind') or ''))}</td>"
            f"<td>{_escape((it.get('note') or '')[:180])}</td></tr>"
            for it in issues
        ) or _empty_row(4)

        summary_cards = (
            f"<div style='display:grid; grid-template-columns:repeat(auto-fit, minmax(180px, 1fr)); gap:.75rem; margin-bottom:1.25rem'>"
            f"<div class='sw-card' style='margin:0'><div class='sw-stat-label'>Verification pass rate</div><div class='sw-stat-value ok'>{pass_rate:.1f}%</div><small>{len(verified_tasks)}/{judged} terminal judged</small></div>"
            f"<div class='sw-card' style='margin:0'><div class='sw-stat-label'>First-pass verified</div><div class='sw-stat-value ok'>{first_pass_rate:.1f}%</div><small>{len(first_pass)}/{len(verified_tasks)} zero-requeue</small></div>"
            f"<div class='sw-card' style='margin:0'><div class='sw-stat-label'>Throughput &amp; Avg Duration</div><div class='sw-stat-value'>{verified_per_hr:.1f}/hr</div><small>avg {avg_dur_label} / task</small></div>"
            f"<div class='sw-card' style='margin:0'><div class='sw-stat-label'>Cost / verified task</div><div class='sw-stat-value'>${cost_per_verified:.4f}</div><small>avg {avg_requeues:.2f} requeues/task</small></div>"
            f"<div class='sw-card' style='margin:0'><div class='sw-stat-label'>Productive vs Failed spend</div><div class='sw-stat-value'>${productive_cost:.4f}</div><small class='bad'>${wasted_cost:.4f} on failed tasks</small></div>"
            f"</div>"
        )
        return _base_html("analytics") + (
            f"<div class='sw-card'><h1>Run Analytics</h1><p class='dim'>Verification efficiency, throughput, retry rates, and cost attribution across agent types and difficulties.</p></div>"
            f"{summary_cards}"
            f"{slow_card}"
            f"<div class='sw-card'><h3>Performance &amp; Cost by Difficulty</h3>"
            f"<div class='sw-table-wrap'><table><thead><tr>"
            f"<th>Difficulty</th><th>Total</th><th>Verified</th><th>Failed</th><th>1st-Pass Rate</th><th>Avg Requeues</th><th>Escalated</th><th>Attributed Cost</th>"
            f"</tr></thead><tbody>{diff_rows}</tbody></table></div></div>"
            f"<div class='sw-card'><h3>Performance by Agent Type</h3>"
            f"<div class='sw-table-wrap'><table><thead><tr>"
            f"<th>Agent Type</th><th>Total</th><th>Verified</th><th>Failed</th><th>1st-Pass Rate</th><th>Avg Requeues</th><th>Attributed Cost</th>"
            f"</tr></thead><tbody>{type_rows}</tbody></table></div></div>"
            f"<div class='sw-card'><h3>Recent Retries &amp; Issues</h3>"
            f"<div class='sw-table-wrap'><table><thead><tr>"
            f"<th>Time</th><th>Task</th><th>Event</th><th>Detail</th>"
            f"</tr></thead><tbody>{issue_rows}</tbody></table></div></div>"
        ) + _end_html()

    @app.get("/report", response_class=HTMLResponse)
    def report(request: Request) -> str:
        rs = store.get_run()
        body = rs.final_report or "<p class='sw-empty'>No final report yet.</p>"
        download_btn = (
            " <a href='/report/download' class='sw-btn'>Download Markdown (.md)</a>"
            if rs.final_report
            else ""
        )
        paper_btn = (
            " <a href='/paper' class='sw-btn'>View Research Paper</a> <form class='sw-form' method='post' action='/create-paper'><button class='sw-btn'>Re-create Paper</button></form>"
            if rs.final_paper
            else (
                " <form class='sw-form' method='post' action='/create-paper'><button class='sw-btn sw-btn-primary'>Create research paper</button></form>"
                if _has_report_source(rs)
                else ""
            )
        )
        return _base_html("report") + (
            f"<div class='sw-card'><div style='display:flex; justify-content:space-between; align-items:center; margin-bottom:.75rem; flex-wrap:wrap; gap:.5rem'>"
            f"<h1>Final Report</h1><div style='display:flex; gap:.5rem; align-items:center'>{paper_btn}{download_btn}</div></div>"
            f"<pre class='result'>{_escape(rs.final_report or '')}</pre>{'' if rs.final_report else body}</div>"
        ) + _end_html()

    @app.get("/report/download")
    def report_download() -> Response:
        rs = store.get_run()
        if not rs.final_report:
            raise HTTPException(status_code=404, detail="No report available yet")
        return Response(
            content=rs.final_report.encode("utf-8"),
            media_type="text/markdown; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="report.md"'},
        )

    paper_job: dict = {
        "running": False,
        "stage": "idle",
        "message": "",
        "error": None,
        "activity": [],
    }

    def _record_paper_progress(stage: str, message: str, partial_md: str | None = None) -> None:
        from datetime import datetime, timezone

        ts = datetime.now(timezone.utc).isoformat()
        paper_job["stage"] = stage
        paper_job["message"] = message
        paper_job["activity"].append({"ts": ts, "stage": stage, "message": message})
        if len(paper_job["activity"]) > 100:
            paper_job["activity"] = paper_job["activity"][-100:]
        if partial_md and partial_md.strip():
            store.save_paper(partial_md)

    @app.post("/create-paper")
    def create_paper() -> RedirectResponse:
        import threading

        rs = store.get_run()
        report_text = rs.final_report or ""
        if not report_text.strip():
            for p in (Path("report.md"), Path(artefacts_path) / "report.md", Path("runs/01/report.md")):
                if p.is_file():
                    try:
                        report_text = p.read_text(encoding="utf-8")
                        break
                    except Exception:
                        pass
        if not report_text.strip():
            tasks = store.get_tasks(["verified"])
            if tasks:
                report_text = store.format_report(tasks, question=rs.question)
        if not report_text.strip():
            raise HTTPException(status_code=400, detail="No final report available to create a research paper from.")

        if paper_job["running"]:
            return RedirectResponse("/paper", status_code=303)

        has_live_llm = llm is not None and (
            bool(getattr(getattr(llm, "config", None), "api_key", ""))
            or bool(getattr(getattr(llm, "cfg", None), "api_key", ""))
        )

        paper_job["running"] = True
        paper_job["error"] = None
        paper_job["activity"] = []
        _record_paper_progress("start", "Starting agentic paper generation loop...")

        def _worker() -> None:
            try:
                paper_text = generate_research_paper(
                    report_text,
                    question=rs.question,
                    llm=llm,
                    store=store,
                    vectors=vectors,
                    artefacts_path=artefacts_path,
                    on_progress=_record_paper_progress,
                )
                store.save_paper(paper_text)
                _record_paper_progress("done", f"Research paper ready ({len(paper_text)} chars)")
            except Exception as exc:  # noqa: BLE001
                paper_job["error"] = f"{type(exc).__name__}: {exc}"
                _record_paper_progress("error", f"Failed: {type(exc).__name__}: {exc}")
            finally:
                paper_job["running"] = False

        if has_live_llm:
            threading.Thread(target=_worker, daemon=True).start()
        else:
            _worker()

        return RedirectResponse("/paper", status_code=303)

    @app.get("/paper/api")
    def paper_api() -> Response:
        rs = store.get_run()
        return Response(
            json.dumps(
                {
                    "running": paper_job["running"],
                    "stage": paper_job["stage"],
                    "message": paper_job["message"],
                    "error": paper_job["error"],
                    "activity": paper_job["activity"],
                    "paper": rs.final_paper or "",
                }
            ),
            media_type="application/json",
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/paper", response_class=HTMLResponse)
    def paper(request: Request) -> str:
        rs = store.get_run()
        paper_md = rs.final_paper
        is_running = paper_job["running"]
        pill = (
            "<span id='paper-pill' class='pill ok'>generating...</span>"
            if is_running
            else (
                "<span id='paper-pill' class='pill bad'>error</span>"
                if paper_job["error"]
                else ("<span id='paper-pill' class='pill ok'>ready</span>" if paper_md else "<span id='paper-pill'></span>")
            )
        )
        btn_label = "Generating paper..." if is_running else ("Re-generate paper" if paper_md else "Create Research Paper")
        btn_disabled = "disabled style='opacity:.6;cursor:wait'" if is_running else ""
        actions = (
            f"<div style='display:flex; gap:.5rem; align-items:center'>"
            f"{'<a id=\"paper-dl\" href=\"/paper/download\" class=\"sw-btn sw-btn-primary\">Download Paper (.md)</a>' if paper_md else '<a id=\"paper-dl\" href=\"/paper/download\" class=\"sw-btn sw-btn-primary\" style=\"display:none\">Download Paper (.md)</a>'}"
            f"<form class='sw-form' method='post' action='/create-paper'><button id='paper-gen-btn' class='sw-btn{' sw-btn-primary' if not paper_md else ''}' {btn_disabled}>{btn_label}</button></form>"
            f"<a href='/report' class='sw-btn'>View Report</a>"
            f"</div>"
            if (paper_md or is_running or _has_report_source(rs))
            else "<span class='dim'>Generate or publish a final report first</span>"
        )
        log_rows = "".join(
            f"<div class='line'><code>{_escape(r['ts'])[11:19]}</code> <b>{_escape(r['stage'])}</b> {_escape(r['message'])}</div>"
            for r in paper_job["activity"]
        ) or "<div class='sw-empty'>Click 'Create Research Paper' or 'Re-generate paper' to run the agentic loop.</div>"
        show_log = "block" if (is_running or paper_job["activity"]) else "none"
        activity_card = (
            f"<div id='paper-log-card' class='sw-card' style='display:{show_log}'>"
            f"<h3>Paper Agent Live Activity <small id='paper-live-msg'>{_escape(paper_job['message'])}</small></h3>"
            f"<div id='paper-log' class='view' style='max-height:240px'>{log_rows}</div></div>"
        )
        body = (
            f"<pre id='paper-body' class='result'>{_escape(paper_md or '')}</pre>"
            if (paper_md or is_running)
            else "<div id='paper-empty' class='sw-empty'>No research paper generated yet. Click 'Create Research Paper' to compile the final report into a publication-grade paper.</div><pre id='paper-body' class='result' style='display:none'></pre>"
        )
        script = """
        <script>
        function esc(s) {
          return String(s||'').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;').replace(/'/g,'&#x27;');
        }
        function pollPaper() {
          fetch('/paper/api').then(r=>r.json()).then(d=>{
            var pill = document.getElementById('paper-pill');
            var btn = document.getElementById('paper-gen-btn');
            var dl = document.getElementById('paper-dl');
            var logCard = document.getElementById('paper-log-card');
            var logBox = document.getElementById('paper-log');
            var liveMsg = document.getElementById('paper-live-msg');
            var body = document.getElementById('paper-body');
            var empty = document.getElementById('paper-empty');
            if (pill) {
              if (d.running) { pill.className='pill ok'; pill.textContent='generating...'; }
              else if (d.error) { pill.className='pill bad'; pill.textContent='error'; }
              else if (d.paper) { pill.className='pill ok'; pill.textContent='ready'; }
            }
            if (btn) {
              if (d.running) {
                btn.disabled = true;
                btn.textContent = 'Generating paper...';
                btn.style.opacity = '0.6';
                btn.style.cursor = 'wait';
              } else {
                btn.disabled = false;
                btn.textContent = d.paper ? 'Re-generate paper' : 'Create Research Paper';
                btn.style.opacity = '1';
                btn.style.cursor = 'pointer';
              }
            }
            if (dl && d.paper) { dl.style.display = 'inline-block'; }
            if (d.activity && d.activity.length > 0 && logCard && logBox) {
              logCard.style.display = 'block';
              logBox.innerHTML = d.activity.map(function(r){
                return '<div class="line"><code>'+esc((r.ts||'').slice(11,19))+'</code> <b>'+esc(r.stage||'')+'</b> '+esc(r.message||'')+'</div>';
              }).join('');
              logBox.scrollTop = logBox.scrollHeight;
            }
            if (liveMsg) { liveMsg.textContent = d.running ? ('— ' + (d.message||'')) : ''; }
            if (d.paper && body) {
              if (empty) empty.style.display = 'none';
              body.style.display = 'block';
              body.textContent = d.paper;
            }
          }).catch(function(){});
        }
        setInterval(pollPaper, 2000);
        </script>
        """
        return _base_html("paper") + (
            f"{activity_card}"
            f"<div class='sw-card'><div style='display:flex; justify-content:space-between; align-items:center; margin-bottom:.75rem; flex-wrap:wrap; gap:.5rem'>"
            f"<h1>Research Paper {pill}</h1>{actions}</div>{body}</div>"
        ) + _end_html() + script

    @app.get("/paper/download")
    def paper_download() -> Response:
        rs = store.get_run()
        if not rs.final_paper:
            raise HTTPException(status_code=404, detail="No research paper available yet")
        return Response(
            content=rs.final_paper.encode("utf-8"),
            media_type="text/markdown; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="paper.md"'},
        )

    @app.post("/set-priority")
    def set_priority(id: int = Form(...), priority: int = Form(0)) -> RedirectResponse:
        store.set_priority(id, priority)
        return RedirectResponse("/", status_code=303)

    @app.post("/edit-desc")
    def edit_desc(id: int = Form(...), description: str = Form(...)) -> RedirectResponse:
        store.set_description(id, description)
        return RedirectResponse("/", status_code=303)

    @app.post("/set-state")
    def set_state(id: int = Form(...), state: str = Form(...)):
        store.transition(id, state)
        return RedirectResponse("/", status_code=303)

    @app.post("/add-task")
    def add_task(title: str = Form(...), description: str = Form(...), agent_type: str = Form(""), priority: int = Form(0), difficulty: str = Form("medium")) -> RedirectResponse:
        store.add_task(title, description, agent_type or None, priority, "proposed", "dashboard", difficulty=difficulty)
        return RedirectResponse("/", status_code=303)

    @app.post("/end")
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
        return RedirectResponse("/run", status_code=303)

    @app.get("/task/{task_id}", response_class=HTMLResponse)
    def task_detail(request: Request, task_id: int) -> str:
        t = store.get_task(task_id)
        if not t:
            return _base_html("queue") + f"<div class='sw-card'><h1>Task #{task_id}</h1><p>Not found.</p></div>" + _end_html()
        activity = store.get_activity(task_id)
        verdicts = store.get_verdicts(task_id)
        artefacts = store.get_artefacts(task_id)

        activity_html = "".join(_activity_line(a) for a in activity) or "<div class='sw-empty'>no activity yet</div>"

        artefact_rows = "".join(
            f"<tr><td><a href='/task/{task_id}/artefacts/{_escape(a['name'])}'>{_escape(a['name'])}</a></td>"
            f"<td>{a['size']} B</td><td>{_escape(a['kind'] or 'text')}</td>"
            f"<td><a href='/task/{task_id}/artefacts/{_escape(a['name'])}/download'>(download)</a></td></tr>"
            for a in artefacts
        ) or _empty_row(4)

        awaiting = t.id in {x.id for x in store.get_completed_unverified(older_than_seconds=60)}
        state_marker = ' <span class="pill bad">awaiting verification</span>' if awaiting else ''
        review_rows = "".join(
            f"<div class='line'><code>{_escape(v['ts'])[11:19]}</code> "
            f"{_pill(v['decision'])} {_escape(v['note'] or '')}</div>"
            for v in verdicts
        )
        review_html = review_rows or "<div class='sw-empty'>no reviews yet</div>"
        tusage = store.get_task_usage(task_id)
        usage_rows = "".join(
            f"<tr><td>{_escape(u['model'] or '(default)')}</td><td>{u['tokens_in']}</td>"
            f"<td>{u['tokens_out']}</td><td>{u['cost']:.4f}</td></tr>"
            for u in tusage
        ) or "<tr><td colspan='4' class='sw-empty'>no usage recorded</td></tr>"
        usage_card = (
            "<div class='sw-card'><h3>Usage</h3>"
            f"<div class='sw-table-wrap'><table><thead><tr><th>Model</th><th>Tokens in</th>"
            f"<th>Tokens out</th><th>Cost</th></tr></thead><tbody>{usage_rows}</tbody></table></div></div>"
            if tusage
            else ""
        )
        body = _base_html("queue") + f"""
        <div class='sw-card'>
          <h1>Task #{t.id}: {_escape(t.title)}</h1>
          <p><b>State:</b> {_pill(t.state)}{state_marker} &nbsp; <b>Agent:</b> {_escape(t.required_agent_type or '-')} &nbsp; <b>Difficulty:</b> {_diff_pill(t.difficulty)}</p>
        </div>

        <div class='sw-card'>
          <h3>Description</h3>
          <p>{_escape(t.description)}</p>
        </div>

        <div class='sw-card'>
          <h3>Result</h3>
          <pre class='result'>{_escape(t.result or '(none yet)')}</pre>
        </div>

        {usage_card}

        <div class='sw-card'>
          <div class='sw-fields' style='margin-bottom:.75rem'>
            <button id='btnAct' class='sw-btn sw-btn-primary' onclick="switchTab('activity')">Activity</button>
            <button id='btnTr'  class='sw-btn' onclick="switchTab('transcript')">Raw transcript</button>
            <label><input type='checkbox' id='scroll' checked> auto-scroll</label>
            <span class='dim' id='liveState'></span>
          </div>
          <div id='view-activity' style='display:block' class='view'>
            <h3>Live activity (task #{task_id})</h3>
            <div id='activity'>{activity_html}</div>
          </div>
          <div id='view-transcript' style='display:none' class='view'>
            <h3>Raw LLM transcript (task #{task_id})</h3>
            <pre id='transcript' class='result'>{_escape(store.full_transcript(task_id)) or ''}</pre>
          </div>
        </div>

        <div class='sw-card'>
          <h3>Review history</h3>
          {review_html}
        </div>

        <div class='sw-card'>
          <h3>Artefacts</h3>
          <div class='sw-table-wrap'><table><thead><tr><th>Name</th><th>Size</th><th>Kind</th><th>Get</th></tr></thead><tbody>{artefact_rows}</tbody></table></div>
        </div>
        <p><a href='/'>&larr; back to queue</a></p>
        <script>
        var taskId = {task_id};
        var evs = {{
          activity: new EventSource('/task/'+taskId+'/stream?kind=activity'),
          transcript: new EventSource('/task/'+taskId+'/stream?kind=transcript')
        }};
        evs.activity.onmessage = function(e) {{
          document.getElementById('activity').insertAdjacentHTML('beforeend', e.data);
          if (document.getElementById('scroll').checked) document.getElementById('view-activity').scrollTop = 1e9;
        }};
        evs.transcript.onmessage = function(e) {{
          var el = document.getElementById('transcript');
          try {{ el.textContent += JSON.parse(e.data); }} catch (_) {{ el.textContent += e.data; }}
          if (document.getElementById('scroll').checked) el.scrollTop = 1e9;
        }};
        function switchTab(which) {{
          var viewAct = document.getElementById('view-activity').style.display   = which==='activity'?'block':'none';
          var viewTr  = document.getElementById('view-transcript').style.display = which==='transcript'?'block':'none';
          document.getElementById('btnAct').className = which==='activity' ? 'sw-btn sw-btn-primary' : 'sw-btn';
          document.getElementById('btnTr').className  = which==='transcript' ? 'sw-btn sw-btn-primary' : 'sw-btn';
          document.getElementById('liveState').textContent = '(watching '+which+')';
        }}
        </script>
        """ + _end_html()
        return body

    @app.get("/task/{task_id}/stream")
    async def task_stream(request: Request, task_id: int, kind: str = "activity", after: int = 0) -> StreamingResponse:
        async def gen():
            after_id = after
            last_heartbeat = time.time()
            while True:
                if await request.is_disconnected():
                    break
                if kind == "activity":
                    rows = store.get_activity(task_id, after_id)
                    for r in rows:
                        yield f"event: message\ndata: {_activity_line(r)}\n\n"
                        after_id = r["id"]
                elif kind == "transcript":
                    rows = store.get_transcript(task_id, after_id)
                    for r in rows:
                        yield f"event: message\ndata: {json.dumps(r['delta'])}\n\n"
                        after_id = r["id"]
                if time.time() - last_heartbeat > 15:
                    yield ": keepalive\n\n"
                    last_heartbeat = time.time()
                await asyncio.sleep(1)

        return StreamingResponse(gen(), media_type="text/event-stream")

    def _resolve_artefact(task_id: int, name: str) -> tuple[dict, Path]:
        arts = store.get_artefacts(task_id)
        a = next((x for x in arts if x["name"] == name), None)
        if not a:
            raise HTTPException(404, "artefact not found")
        path = _artefact_path(a["relpath"])
        if not path.is_file():
            raise HTTPException(404, "file missing")
        return a, path

    @app.get("/task/{task_id}/artefacts/{name}")
    def artefact_view(task_id: int, name: str) -> Response:
        a, path = _resolve_artefact(task_id, name)
        if a.get("kind") == "image":
            return Response(content=path.read_bytes(), media_type=a.get("mime") or "image/png")
        content = path.read_text(errors="replace")
        return Response(
            content=_base_html() +
            f"<h2>Artefact: {_escape(a['name'])} <small>({a['size']} B, {_escape(a['kind'] or 'text')})</small></h2>"
            f"<pre class='result'>{_escape(content)}</pre>"
            f"<p><a href='/task/{task_id}/artefacts/{_escape(a['name'])}/download'>download</a> &middot; "
            f"<a href='/task/{task_id}'>&larr; back to task</a></p>" + _end_html(),
            media_type="text/html",
        )

    @app.get("/task/{task_id}/artefacts/{name}/download")
    def artefact_download(task_id: int, name: str) -> Response:
        a, path = _resolve_artefact(task_id, name)
        return Response(
            content=path.read_bytes(),
            media_type="application/octet-stream",
            headers={"Content-Disposition": f'attachment; filename="{a["name"]}"'},
        )

    @app.get("/health")
    def health() -> dict:
        return {"ok": True}

    return app