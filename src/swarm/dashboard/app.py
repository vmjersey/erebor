"""FastAPI dashboard for monitoring and user intervention, served inside the daemon process."""
from __future__ import annotations

import html
import json
import time
from pathlib import Path

from fastapi import FastAPI, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse, Response, StreamingResponse

from ..llm import Budget
from ..store.db import TaskStore
from ..store.vectors import VectorStore


def _base_html() -> str:
    return """
    <!doctype html><html lang="en"><head><meta charset="utf-8">
    <title>Swarm Dashboard</title>
    <style>
      body{font-family:system-ui,sans-serif;margin:1.5rem;color:#222}
      table{border-collapse:collapse;width:100%;margin-top:1rem}
      th,td{border:1px solid #ddd;padding:.4rem .6rem;text-align:left;vertical-align:top}
      th{background:#f5f5f5} .ok{color:#0a0}.bad{color:#a00}.dim{color:#888}
      a{color:#06c} input,select{padding:.2rem} form{display:inline}
    </style></head><body>
    <h1>Swarm Dashboard</h1>
    <nav>[ <a href="/">Queue</a> | <a href="/flights">Flights</a> | <a href="/agents">Agents</a> |
      <a href="/run">Run</a> | <a href="/report">Report</a> | <a href="/usage">Usage</a> ]</nav>
    <div id="content">
    """


def _end_html() -> str:
    return "</div></body></html>"


def build_app(store: TaskStore, vectors: VectorStore | None, budget: Budget, artefacts_path: str = "artefacts") -> FastAPI:
    app = FastAPI(title="Swarm Dashboard")

    def _escape(s: str | None) -> str:
        return html.escape(s or "")

    def _artefact_path(relpath: str) -> Path:
        return Path(artefacts_path) / relpath

    def _activity_line(r: dict) -> str:
        detail = _escape(r.get("detail") or "")[:200]
        extra = f" <span class='dim'>{detail}</span>" if detail else ""
        return (
            f"<div class='line'><code>{_escape(r['ts'])[11:19]}</code> "
            f"<b>{_escape(r['stage'])}</b> {_escape(r['message'])}{extra}</div>"
        )

    @app.get("/", response_class=HTMLResponse)
    def index(request: Request, state: str = "") -> str:
        tasks = store.get_tasks()
        if state:
            tasks = [t for t in tasks if t.state == state]
        stale_completed = {t.id for t in store.get_completed_unverified(older_than_seconds=60)}
        ready = {t.id for t in store.ready_queued()}

        def _state_cell(t) -> str:
            if t.state == "queued" and t.id not in ready:
                return "<b class=bad>queued<br/>(blocked)</b>"
            return f"<b>{t.state}</b>"

        rows = "".join(
            f"<tr><td>{t.id}</td><td><a href='/task/{t.id}'>{_escape(t.title)}</a>"
            f"{' <span class=bad>(awaiting verification)</span>' if t.id in stale_completed else ''}</td><td>{_escape(t.description)[:120]}</td>"
            f"<td>{t.required_agent_type or '-'}</td><td>{t.priority}</td><td>{_state_cell(t)}</td>"
            f"<td><form method='post' action='/set-priority'><input type='hidden' name='id' value='{t.id}'>"
            f"<input name='priority' size='3' value='{t.priority}'> <button>Set</button></form></td>"
            f"<td><form method='post' action='/edit-desc'><input type='hidden' name='id' value='{t.id}'>"
            f"<input name='description' size='30' placeholder='edit desc'> <button>Edit</button></form></td>"
            f"<td><form method='post' action='/end'><input type='hidden' name='id' value='{t.id}'><button>End</button></form></td></tr>"
            for t in tasks
        )
        states = sorted({t.state for t in store.get_tasks()})
        opts = "".join(f"<option value='{s}'>{s}</option>" for s in states)
        return _base_html() + (
            f"<h2>Queue <small>({len(tasks)} shown)</small></h2>"
            f"<form method='get' action='/'><label>State:</label><select name='state'><option value=''>all</option>{opts}</select>"
            f"<button>Filter</button></form>"
            f"<hr><h3>Add Task (-> proposed)</h3>"
            f"<form method='post' action='/add-task'>Title <input name='title' required> Desc "
            f"<input name='description' size='40' required> Agent type <input name='agent_type'> Priority "
            f"<input name='priority' size='3' value='0'> <button>Propose</button></form>"
            f"<table><tr><th>ID</th><th>Title</th><th>Desc</th><th>Agent</th><th>Priority</th><th>State</th>"
            f"<th>Priority</th><th>Edit</th><th>End</th></tr>{rows}</table>"
        ) + _end_html()

    @app.get("/flights", response_class=HTMLResponse)
    def flights(request: Request) -> str:
        rows = "".join(
            f"<tr><td>{f.id}</td><td>{f.name}</td><td>{f.priority}</td><td>{store.task_ids_in_flight(f.id)}</td></tr>"
            for f in store.get_flights()
        )
        return _base_html() + f"<h2>Flights</h2><table><tr><th>ID</th><th>Name</th><th>Priority</th><th>Task IDs</th></tr>{rows}</table>" + _end_html()

    @app.get("/agents", response_class=HTMLResponse)
    def agents(request: Request) -> str:
        rows = "".join(
            f"<tr><td>{a.id}</td><td>{_escape(a.uid[:8]) or '-'}</td><td>{_escape(a.name)}</td>"
            f"<td>{_escape(a.current_type or a.agent_type)}</td><td><code>{_escape(a.workdir or '-')}</code></td>"
            f"<td>{_escape(a.hostname) or '-'}</td><td>{a.status}</td><td>{a.pid or '-'}</td>"
            f"<td>{_escape((a.created_at or '')[:19]) or '-'}</td></tr>"
            for a in store.get_agents()
        )
        return _base_html() + (
            f"<h2>Agents</h2><table>"
            f"<tr><th>ID</th><th>UID</th><th>Name</th><th>Type</th><th>Workdir</th><th>Host</th><th>Status</th><th>PID</th><th>Created</th></tr>"
            f"{rows}</table>"
        ) + _end_html()

    @app.get("/run", response_class=HTMLResponse)
    def run(request: Request) -> str:
        rs = store.get_run()
        publish = "" if rs.status == "answered" else (
            "<form method='post' action='/publish-report'><button>Publish report</button></form>"
        )
        return _base_html() + (
            f"<h2>Run</h2><p><b>Status:</b> {rs.status}</p><p><b>Question:</b> {rs.question}</p>"
            f"<p><b>Started:</b> {rs.started_at or '-'}</p>"
            f"<p><b>Report:</b> {publish} {'<a href=/report>view</a>' if rs.final_report else 'none yet'}</p>"
        ) + _end_html()

    @app.post("/publish-report")
    def publish_report() -> RedirectResponse:
        rs = store.get_run()
        verified = store.get_tasks(["verified"])
        lines = ["# Research Report", ""]
        if rs.question:
            lines.append(f"Question: {rs.question}")
        for t in sorted(verified, key=lambda x: -x.priority):
            lines.append(f"\n## {t.title}\n\n{t.description}\n\n{t.result or ''}")
        rs.final_report = "\n".join(lines).strip() or None
        rs.status = "answered"
        store.set_run(rs)
        return RedirectResponse("/run", status_code=303)

    @app.get("/usage", response_class=HTMLResponse)
    def usage(request: Request) -> str:
        c = store.get_counters()
        tin = int(c.get("tokens_in", 0))
        tout = int(c.get("tokens_out", 0))
        cost = float(c.get("cost", 0.0)) or 0.0
        return _base_html() + (
            f"<h2>Usage</h2><table><tr><th>Tokens in</th><th>Tokens out</th><th>Cost</th></tr>"
            f"<tr><td>{tin}</td><td>{tout}</td><td>{cost:.4f}</td></tr></table>"
        ) + _end_html()

    @app.get("/report", response_class=HTMLResponse)
    def report(request: Request) -> str:
        rs = store.get_run()
        body = rs.final_report or "<p><i>No final report yet.</i></p>"
        return _base_html() + f"<h2>Final Report</h2>{body}" + _end_html()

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
    def add_task(title: str = Form(...), description: str = Form(...), agent_type: str = Form(""), priority: int = Form(0)) -> RedirectResponse:
        store.add_task(title, description, agent_type or None, priority, "proposed", "dashboard")
        return RedirectResponse("/", status_code=303)

    @app.post("/end")
    def end(id: int = Form(...)) -> RedirectResponse:
        rs = store.get_run()
        rs.status = "ended"
        store.set_run(rs)
        return RedirectResponse("/", status_code=303)

    @app.get("/task/{task_id}", response_class=HTMLResponse)
    def task_detail(request: Request, task_id: int) -> str:
        t = store.get_task(task_id)
        if not t:
            return _base_html() + f"<h2>Task #{task_id}</h2><p>Not found.</p>" + _end_html()
        activity = store.get_activity(task_id)
        verdicts = store.get_verdicts(task_id)
        artefacts = store.get_artefacts(task_id)

        activity_html = "".join(_activity_line(a) for a in activity) or "<div class='dim'>no activity yet</div>"

        artefact_rows = "".join(
            f"<tr><td><a href='/task/{task_id}/artefacts/{_escape(a['name'])}'>{_escape(a['name'])}</a></td>"
            f"<td>{a['size']} B</td><td>{_escape(a['kind'] or 'text')}</td>"
            f"<td><a href='/task/{task_id}/artefacts/{_escape(a['name'])}/download'>(download)</a></td></tr>"
            for a in artefacts
        ) or "<tr><td colspan='4' class='dim'>no artefacts yet</td></tr>"

        awaiting = t.id in {x.id for x in store.get_completed_unverified(older_than_seconds=60)}
        state_marker = '<span class="bad"> (awaiting verification)</span>' if awaiting else ''
        review_rows = "".join(
            f"<div class='line'><code>{_escape(v['ts'])[11:19]}</code> "
            f"<b>{_escape(v['decision'])}</b> {_escape(v['note'] or '')}</div>"
            for v in verdicts
        )
        review_html = review_rows or "<div class='dim'>no reviews yet</div>"
        body = _base_html() + f"""
        <h2>Task #{t.id}: {_escape(t.title)}</h2>
        <p><b>State:</b> {t.state}{state_marker} &nbsp; <b>Agent:</b> {t.required_agent_type or '-'} &nbsp; <b>Priority:</b> {t.priority}</p>
        <p><b>Description:</b> {_escape(t.description)}</p>

        <h3>Review history</h3>
        {review_html}

        <h3>Result</h3>
        <pre class='result'>{_escape(t.result or '(none yet)')}</pre>

        <div>
          <button id='btnAct' onclick="switchTab('activity')">Activity</button>
          <button id='btnTr'  onclick="switchTab('transcript')">Raw transcript</button>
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

        <h3>Artefacts</h3>
        <table><tr><th>Name</th><th>Size</th><th>Kind</th><th>Get</th></tr>{artefact_rows}</table>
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
          el.textContent += e.data;
          if (document.getElementById('scroll').checked) el.scrollTop = 1e9;
        }};
        function switchTab(which) {{
          document.getElementById('view-activity').style.display   = which==='activity'?'block':'none';
          document.getElementById('view-transcript').style.display = which==='transcript'?'block':'none';
          document.getElementById('liveState').textContent = '(watching '+which+')';
        }}
        </script>
        """ + _end_html()
        return body

    @app.get("/task/{task_id}/stream")
    def task_stream(task_id: int, kind: str = "activity", after: int = 0) -> StreamingResponse:
        def gen():
            after_id = after
            last_heartbeat = time.time()
            while True:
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
                time.sleep(1)

        return StreamingResponse(gen(), media_type="text/event-stream")

    @app.get("/task/{task_id}/artefacts/{name}")
    def artefact_view(task_id: int, name: str) -> Response:
        arts = store.get_artefacts(task_id)
        a = next((x for x in arts if x["name"] == name), None)
        if not a:
            raise HTTPException(404, "artefact not found")
        path = _artefact_path(a["relpath"])
        if not path.is_file():
            raise HTTPException(404, "file missing")
        content = path.read_text(errors="replace")
        if a.get("kind") == "image":
            return Response(content=path.read_bytes(), media_type=a.get("mime") or "image/png")
        return Response(
            content=f"<!doctype html>" + _base_html() +
            f"<h2>Artefact: {_escape(a['name'])} <small>({a['size']} B, {_escape(a['kind'] or 'text')})</small></h2>"
            f"<pre class='result'>{_escape(content)}</pre>"
            f"<p><a href='/task/{task_id}/artefacts/{_escape(a['name'])}/download'>download</a> &middot; "
            f"<a href='/task/{task_id}'>&larr; back to task</a></p>" + _end_html(),
            media_type="text/html",
        )

    @app.get("/task/{task_id}/artefacts/{name}/download")
    def artefact_download(task_id: int, name: str) -> Response:
        arts = store.get_artefacts(task_id)
        a = next((x for x in arts if x["name"] == name), None)
        if not a:
            raise HTTPException(404, "artefact not found")
        path = _artefact_path(a["relpath"])
        if not path.is_file():
            raise HTTPException(404, "file missing")
        return Response(
            content=path.read_bytes(),
            media_type="application/octet-stream",
            headers={"Content-Disposition": f'attachment; filename="{a["name"]}"'},
        )

    @app.get("/health")
    def health() -> dict:
        return {"ok": True}

    return app