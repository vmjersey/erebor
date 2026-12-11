"""Task detail view, live SSE stream, artefact viewer/download, and health endpoint."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
import time

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse, Response, StreamingResponse

from ..context import DashboardContext
from ..rendering import (
    _activity_line,
    _agent_chip,
    _base_html,
    _diff_pill,
    _empty_row,
    _end_html,
    _escape,
    _fmt_bytes,
    _pill,
    _rel_time,
)


def build_tasks_router(ctx: DashboardContext) -> APIRouter:
    router = APIRouter()
    store = ctx.store

    @router.get("/task/{task_id}", response_class=HTMLResponse)
    def task_detail(task_id: int) -> HTMLResponse:
        t = store.get_task(task_id)
        if not t:
            return HTMLResponse(
                _base_html("queue") + f"<div class='sw-card'><h1>Task #{task_id}</h1><p>Not found.</p></div>" + _end_html(),
                status_code=404,
            )
        activity = store.get_activity(task_id)
        verdicts = store.get_verdicts(task_id)
        artefacts = sorted(
            store.get_artefacts(task_id),
            key=lambda a: (str(a.get("created_at") or ""), int(a.get("id") or 0)),
            reverse=True,
        )

        def _fmt_ts(ts: str | None) -> str:
            raw = str(ts or "").strip()
            if not raw:
                return "-"
            short = raw[:19].replace("T", " ")
            return f"<code title='{_escape(raw)}' style='white-space:nowrap'>{_escape(short)}</code>"

        activity_html = "".join(_activity_line(a) for a in activity) or "<div class='sw-empty'>no activity yet</div>"
        artefact_rows = "".join(
            f"<tr><td><a href='/task/{task_id}/artefacts/{_escape(a['name'])}'>{_escape(a['name'])}</a></td>"
            f"<td title='{int(a['size'] or 0):,} B'>{_fmt_bytes(a['size'])}</td><td>{_escape(a['kind'] or 'text')}</td>"
            f"<td>{_fmt_ts(a.get('created_at'))}</td>"
            f"<td><a href='/task/{task_id}/artefacts/{_escape(a['name'])}/download'>(download)</a></td></tr>"
            for a in artefacts
        ) or _empty_row(5)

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
            f"<tr><td><b>{_escape(u['model'] or '(default)')}</b></td><td>{int(u['tokens_in']):,}</td>"
            f"<td>{int(u['tokens_out']):,}</td><td>${float(u['cost']):.4f}</td></tr>"
            for u in tusage
        ) or "<tr><td colspan='4' class='sw-empty'>no usage recorded</td></tr>"
        usage_card = (
            "<div class='sw-card'><h3>Usage</h3>"
            f"<div class='sw-table-wrap'><table><thead><tr><th>Model</th><th>Tokens in</th>"
            f"<th>Tokens out</th><th>Cost</th></tr></thead><tbody>{usage_rows}</tbody></table></div></div>"
            if tusage
            else ""
        )
        requeue_task_form = (
            f"<form class='sw-form' method='post' action='/requeue' "
            f"onsubmit=\"return confirm('Requeue task #{t.id}? This clears its current result and returns it to queued.')\">"
            f"<input type='hidden' name='id' value='{t.id}'>"
            f"<input type='hidden' name='next' value='/task/{t.id}'>"
            f"<button class='sw-btn'>Requeue Task</button></form>"
            if t.state in ("completed", "failed", "verified", "removed")
            else ""
        )
        end_task_form = (
            f"<form class='sw-form' method='post' action='/end' "
            f"onsubmit=\"return confirm('Remove task #{t.id}? This marks it as removed.')\">"
            f"<input type='hidden' name='id' value='{t.id}'>"
            f"<button class='sw-btn sw-btn-danger'>End Task</button></form>"
            if t.state != "removed"
            else ""
        )
        manage_card = f"""
        <details class='sw-card sw-drawer'>
          <summary>Manage Task (Priority / Description{(' / Requeue' if requeue_task_form else '')}{(' / End' if t.state != 'removed' else '')})</summary>
          <div style='display:flex; flex-direction:column; gap:.85rem'>
            <div class='sw-fields'>
              <form class='sw-fields' method='post' action='/set-priority'>
                <input type='hidden' name='id' value='{t.id}'>
                <input type='hidden' name='next' value='/task/{t.id}'>
                <label for='task-prio'><b>Priority:</b></label>
                <input id='task-prio' type='number' name='priority' value='{t.priority}' style='width:90px'>
                <button class='sw-btn'>Update priority</button>
              </form>
              {requeue_task_form}
              {end_task_form}
            </div>
            <form method='post' action='/edit-desc' style='display:flex; flex-direction:column; gap:.5rem'>
              <input type='hidden' name='id' value='{t.id}'>
              <input type='hidden' name='next' value='/task/{t.id}'>
              <label for='task-desc-edit'><b>Edit description:</b></label>
              <textarea id='task-desc-edit' name='description' required>{_escape(t.description)}</textarea>
              <div><button class='sw-btn sw-btn-primary'>Save description</button></div>
            </form>
          </div>
        </details>
        """
        body = _base_html("queue") + f"""
        <div class='sw-card'>
          <h1>Task #{t.id}: {_escape(t.title)}</h1>
          <div style='display:flex; gap:.75rem; align-items:center; flex-wrap:wrap; margin-top:.4rem'>
            <span><b>State:</b> {_pill(t.state)}{state_marker}</span>
            <span><b>Agent:</b> {_agent_chip(t.required_agent_type)}</span>
            <span><b>Difficulty:</b> {_diff_pill(t.difficulty)}</span>
            <span><b>Priority:</b> {t.priority}</span>
            <span><b>Requeues:</b> {t.requeue_count}</span>
            <span><b>Updated:</b> {_rel_time(t.updated_at or t.created_at)}</span>
          </div>
        </div>

        <div class='sw-card'>
          <h3>Description</h3>
          <p>{_escape(t.description)}</p>
        </div>

        {manage_card}

        <div class='sw-card'>
          <div style='display:flex; justify-content:space-between; align-items:center; margin-bottom:.5rem'>
            <h3 style='margin:0'>Result</h3>
            <button type='button' class='sw-btn' onclick="navigator.clipboard && navigator.clipboard.writeText(document.getElementById('task-result').textContent).then(function(){{this.textContent='Copied'}}.bind(this))">Copy</button>
          </div>
          <pre id='task-result' class='result'>{_escape(t.result or '(none yet)')}</pre>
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

        <details class='sw-card sw-drawer' open>
          <summary>Artefacts ({len(artefacts)})</summary>
          <div class='sw-table-wrap' style='max-height:320px; overflow-y:auto'><table><thead><tr><th>Name</th><th>Size</th><th>Kind</th><th>Completed (UTC)</th><th>Get</th></tr></thead><tbody>{artefact_rows}</tbody></table></div>
        </details>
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
          document.getElementById('view-activity').style.display   = which==='activity'?'block':'none';
          document.getElementById('view-transcript').style.display = which==='transcript'?'block':'none';
          document.getElementById('btnAct').className = which==='activity' ? 'sw-btn sw-btn-primary' : 'sw-btn';
          document.getElementById('btnTr').className  = which==='transcript' ? 'sw-btn sw-btn-primary' : 'sw-btn';
          document.getElementById('liveState').textContent = '(watching '+which+')';
        }}
        </script>
        """ + _end_html()
        return HTMLResponse(body)

    @router.get("/task/{task_id}/stream")
    async def task_stream(request: Request, task_id: int, kind: str = "activity", after: int = 0) -> StreamingResponse:
        if kind not in ("activity", "transcript"):
            raise HTTPException(status_code=400, detail=f"invalid stream kind: {kind!r}")

        async def gen():
            after_id = after
            last_heartbeat = time.time()
            while True:
                if await request.is_disconnected():
                    break
                if kind == "activity":
                    rows = await asyncio.to_thread(store.get_activity, task_id, after_id)
                    for r in rows:
                        yield f"event: message\ndata: {_activity_line(r)}\n\n"
                        after_id = r["id"]
                else:
                    rows = await asyncio.to_thread(store.get_transcript, task_id, after_id)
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
        path = ctx.artefact_path(a["relpath"])
        if not path.is_file():
            raise HTTPException(404, "file missing")
        return a, path

    @router.get("/task/{task_id}/artefacts/{name}")
    def artefact_view(task_id: int, name: str) -> Response:
        a, path = _resolve_artefact(task_id, name)
        if a.get("kind") == "image":
            return Response(content=path.read_bytes(), media_type=a.get("mime") or "image/png")
        content = path.read_text(errors="replace")
        return Response(
            content=_base_html() +
            f"<h2>Artefact: {_escape(a['name'])} <small title='{int(a['size'] or 0):,} B'>({_fmt_bytes(a['size'])}, {_escape(a['kind'] or 'text')})</small></h2>"
            f"<pre class='result'>{_escape(content)}</pre>"
            f"<p><a href='/task/{task_id}/artefacts/{_escape(a['name'])}/download'>download</a> &middot; "
            f"<a href='/task/{task_id}'>&larr; back to task</a></p>" + _end_html(),
            media_type="text/html",
        )

    @router.get("/task/{task_id}/artefacts/{name}/download")
    def artefact_download(task_id: int, name: str) -> Response:
        a, path = _resolve_artefact(task_id, name)
        safe_filename = (
            str(a.get("name") or "download")
            .replace("\r", "")
            .replace("\n", "")
            .replace("\\", "_")
            .replace('"', "_")
        ) or "download"
        return Response(
            content=path.read_bytes(),
            media_type="application/octet-stream",
            headers={"Content-Disposition": f'attachment; filename="{safe_filename}"'},
        )

    @router.get("/health")
    def health() -> dict:
        return {"ok": True}

    return router
