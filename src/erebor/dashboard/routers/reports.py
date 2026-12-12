"""Final Report and Research Paper views, downloads, and generation triggers."""
from __future__ import annotations

from fastapi import APIRouter, Form, HTTPException
from fastapi.responses import HTMLResponse, RedirectResponse, Response

from ..context import DashboardContext
from ..rendering import (
    _base_html,
    _end_html,
    _escape,
    _markdown_download,
    _no_store_json,
    _render_md,
)


def build_reports_router(ctx: DashboardContext) -> APIRouter:
    router = APIRouter()
    store = ctx.store
    paper_runner = ctx.paper_runner

    @router.post("/publish-report")
    def publish_report() -> RedirectResponse:
        store.finalize_report()
        return RedirectResponse("/report", status_code=303)

    @router.get("/report", response_class=HTMLResponse)
    def report() -> str:
        rs = store.get_run()
        body = rs.final_report or "<p class='sw-empty'>No final report yet.</p>"
        download_btn = (
            " <a href='/report/download' class='sw-btn'>Download Markdown (.md)</a>"
            if rs.final_report
            else ""
        )
        def_turns = paper_runner.default_max_turns
        turns_input = (
            f"<label class='dim' style='font-size:.82rem; display:inline-flex; align-items:center; gap:.25rem'>"
            f"Max loops: <input type='number' name='max_turns' value='{def_turns}' min='5' max='200' style='width:64px'></label>"
        )
        paper_btn = (
            f" <a href='/paper' class='sw-btn'>View Research Paper</a> "
            f"<form class='sw-form' method='post' action='/create-paper' style='display:inline-flex; align-items:center; gap:.4rem'>{turns_input}<button class='sw-btn'>Re-create Paper</button></form>"
            if rs.final_paper
            else (
                f" <form class='sw-form' method='post' action='/create-paper' style='display:inline-flex; align-items:center; gap:.4rem'>{turns_input}<button class='sw-btn sw-btn-primary'>Create research paper</button></form>"
                if paper_runner.has_report_source(rs)
                else ""
            )
        )
        report_html = f"<article class='sw-prose'>{_render_md(rs.final_report)}</article>" if rs.final_report else body
        return _base_html("report") + (
            f"<div class='sw-card'><div style='display:flex; justify-content:space-between; align-items:center; margin-bottom:.75rem; flex-wrap:wrap; gap:.5rem'>"
            f"<h1>Final Report</h1><div style='display:flex; gap:.5rem; align-items:center'>{paper_btn}{download_btn}</div></div>"
            f"{report_html}</div>"
        ) + _end_html()

    @router.get("/report/download")
    def report_download() -> Response:
        rs = store.get_run()
        if not rs.final_report:
            raise HTTPException(status_code=404, detail="No report available yet")
        return _markdown_download(rs.final_report, "report.md")

    @router.post("/create-paper")
    def create_paper(max_turns: int | None = Form(None)) -> RedirectResponse:
        if not paper_runner.has_live_llm():
            raise HTTPException(
                status_code=503,
                detail="No configured LLM API key on the daemon. Configure [llm] api_key in erebor.toml and restart the daemon.",
            )
        rs = store.get_run()
        report_text = paper_runner.resolve_report_text(rs)
        if not report_text.strip():
            raise HTTPException(status_code=400, detail="No final report available to create a research paper from.")
        paper_runner.start(rs, report_text, max_turns=max_turns)
        return RedirectResponse("/paper", status_code=303)

    @router.get("/paper/api")
    def paper_api(v: int | None = None) -> Response:
        rs = store.get_run()
        snap = paper_runner.snapshot()
        versions = store.list_paper_versions()
        latest_v = versions[0]["version"] if versions else None
        paper_md = rs.final_paper or ""
        cur_v = latest_v
        is_latest = True
        if v is not None:
            ver_rec = store.get_paper_version(v)
            if not ver_rec:
                raise HTTPException(status_code=404, detail=f"Paper version v{v} not found")
            paper_md = ver_rec["content"]
            cur_v = ver_rec["version"]
            is_latest = latest_v is None or cur_v == latest_v
        return _no_store_json(
            {
                "running": snap["running"],
                "stage": snap["stage"],
                "message": snap["message"],
                "error": snap["error"],
                "activity": snap["activity"],
                "paper": paper_md,
                "paper_html": _render_md(paper_md),
                "version": cur_v,
                "is_latest": is_latest,
                "versions": versions,
            }
        )

    def _render_paper_history(versions: list[dict], viewing_version: int | None) -> str:
        if not versions:
            return ""
        latest_v = versions[0]["version"]
        rows: list[str] = []
        for item in versions:
            ver = item["version"]
            is_latest = ver == latest_v
            is_active = (viewing_version is None and is_latest) or (viewing_version == ver)
            badge = (
                "<span class='pill ok'>latest</span>"
                if is_latest
                else "<span class='pill'>archived</span>"
            )
            active_tag = " <span class='pill state-running'>viewing</span>" if is_active else ""
            ts = _escape((item.get("created_at") or "")[:19].replace("T", " ")) or "-"
            href = "/paper" if is_latest else f"/paper?v={ver}"
            dl_href = "/paper/download" if is_latest else f"/paper/download?v={ver}"
            t_used = int(item.get("turns_used") or 0)
            t_max = int(item.get("max_turns") or 0)
            loops_str = f"{t_used} / {t_max}" if (t_used > 0 and t_max > 0) else (str(t_used) if t_used > 0 else "—")
            rows.append(
                f"<tr data-paper-ver='{ver}' style='cursor:pointer' onclick=\"selectPaperVersion({ver}, event)\">"
                f"<td><b>v{ver}</b> {badge}{active_tag}</td>"
                f"<td><a href='{href}' onclick=\"return selectPaperVersion({ver}, event)\" style='font-weight:600'>{_escape(item.get('title') or 'Research Paper')}</a></td>"
                f"<td>{int(item.get('verified_tasks') or 0)}</td>"
                f"<td><code>{loops_str}</code></td>"
                f"<td>{int(item.get('length') or 0):,} chars</td>"
                f"<td><code>{ts}</code></td>"
                f"<td style='white-space:nowrap' onclick='event.stopPropagation()'>"
                f"<a href='{href}' onclick=\"return selectPaperVersion({ver}, event)\" class='sw-btn' style='font-size:.78rem'>View</a> "
                f"<a href='{dl_href}' class='sw-btn' style='font-size:.78rem'>Download</a>"
                f"</td></tr>"
            )
        open_attr = " open" if viewing_version is not None else ""
        return (
            f"<details id='paper-history-card' class='sw-card sw-drawer'{open_attr}>"
            f"<summary>Paper History <small id='paper-history-count' class='dim'>({len(versions)} version{'s' if len(versions) != 1 else ''})</small></summary>"
            f"<div class='sw-table-wrap' style='max-height:360px; overflow-y:auto; margin-top:.65rem'><table><thead><tr>"
            f"<th>Version</th><th>Title</th><th>Verified Tasks</th><th>Loops</th><th>Size</th><th>Created (UTC)</th><th>Actions</th>"
            f"</tr></thead><tbody id='paper-history-body'>{''.join(rows)}</tbody></table></div></details>"
        )

    @router.get("/paper", response_class=HTMLResponse)
    def paper(v: int | None = None) -> str:
        rs = store.get_run()
        versions = store.list_paper_versions()
        latest_v = versions[0]["version"] if versions else None
        viewing_old = False
        paper_md = rs.final_paper
        if v is not None:
            ver_rec = store.get_paper_version(v)
            if not ver_rec:
                raise HTTPException(status_code=404, detail=f"Paper version v{v} not found")
            paper_md = ver_rec["content"]
            viewing_old = latest_v is not None and ver_rec["version"] != latest_v

        snap = paper_runner.snapshot()
        is_running = snap["running"]
        pill = (
            f"<span id='paper-pill' class='pill'>v{v} (archived)</span>"
            if viewing_old
            else (
                "<span id='paper-pill' class='pill ok'>generating...</span>"
                if is_running
                else (
                    "<span id='paper-pill' class='pill bad'>error</span>"
                    if snap["error"]
                    else ("<span id='paper-pill' class='pill ok'>ready</span>" if paper_md else "<span id='paper-pill'></span>")
                )
            )
        )
        btn_label = "Generating paper..." if is_running else ("Re-generate paper" if rs.final_paper else "Create Research Paper")
        btn_disabled = "disabled style='opacity:.6;cursor:wait'" if is_running else ""
        dl_url = f"/paper/download?v={v}" if viewing_old else "/paper/download"
        dl_label = f"Download v{v} (.md)" if viewing_old else "Download Paper (.md)"
        back_latest = (
            f"<a id='paper-back-latest' href='/paper' onclick=\"return selectPaperVersion(null, event)\" class='sw-btn sw-btn-primary'"
            f"{'' if viewing_old else ' style=\"display:none\"'}>Back to latest</a>"
        )
        def_turns = paper_runner.default_max_turns
        turns_input = (
            f"<label class='dim' style='font-size:.82rem; display:inline-flex; align-items:center; gap:.25rem'>"
            f"Max loops: <input id='paper-max-turns' type='number' name='max_turns' value='{def_turns}' min='1' max='1000' style='width:76px' {'disabled' if is_running else ''}></label>"
        )
        actions = (
            f"<div style='display:flex; gap:.5rem; align-items:center; flex-wrap:wrap'>"
            f"{back_latest}"
            f"{f'<a id=\"paper-dl\" href=\"{dl_url}\" class=\"sw-btn sw-btn-primary\">{dl_label}</a>' if paper_md else '<a id=\"paper-dl\" href=\"/paper/download\" class=\"sw-btn sw-btn-primary\" style=\"display:none\">Download Paper (.md)</a>'}"
            f"<form class='sw-form' method='post' action='/create-paper' style='display:inline-flex; align-items:center; gap:.4rem'>{turns_input}<button id='paper-gen-btn' class='sw-btn{' sw-btn-primary' if not rs.final_paper else ''}' {btn_disabled}>{btn_label}</button></form>"
            f"</div>"
            if (paper_md or is_running or paper_runner.has_report_source(rs))
            else "<span class='dim'>Generate or publish a final report first</span>"
        )
        log_rows = "".join(
            f"<div class='line'><code>{_escape(r['ts'])[11:19]}</code> <b>{_escape(r['stage'])}</b> {_escape(r['message'])}</div>"
            for r in snap["activity"]
        ) or "<div class='sw-empty'>Click 'Create Research Paper' or 'Re-generate paper' to run the agentic loop.</div>"
        show_log = "block" if (is_running or snap["activity"]) else "none"
        log_open = " open" if is_running else ""
        activity_card = (
            f"<details id='paper-log-card' class='sw-card sw-drawer' style='display:{show_log}'{log_open}>"
            f"<summary>Paper Agent Live Activity <small id='paper-live-msg' class='dim'>{_escape(snap['message'])}</small></summary>"
            f"<div id='paper-log' class='view' style='max-height:240px; margin-top:.6rem'>{log_rows}</div></details>"
        )
        history_card = _render_paper_history(versions, v)
        body = (
            f"<article id='paper-body' class='sw-prose'>{_render_md(paper_md or '')}</article>"
            if (paper_md or is_running)
            else "<div id='paper-empty' class='sw-empty'>No research paper generated yet. Click 'Create Research Paper' to compile the final report into a publication-grade paper.</div><article id='paper-body' class='sw-prose' style='display:none'></article>"
        )
        viewing_old_js = "true" if viewing_old else "false"
        viewing_ver_js = str(v) if viewing_old and v is not None else "null"
        katex_assets = (
            "<link rel='stylesheet' href='https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css'>"
            "<script defer src='https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js'></script>"
            "<script defer src='https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js' "
            "onload=\"if(window.renderPaperMath) renderPaperMath(document.getElementById('paper-body'));\"></script>"
        )
        script = f"""
        {katex_assets}
        <script>
        var VIEWING_OLD_PAPER = {viewing_old_js};
        var VIEWING_VERSION = {viewing_ver_js};
        function renderPaperMath(el) {{
          if (!el || typeof window.renderMathInElement !== 'function') return;
          try {{
            window.renderMathInElement(el, {{
              delimiters: [
                {{left: '$$', right: '$$', display: true}},
                {{left: '\\\\[', right: '\\\\]', display: true}},
                {{left: '$', right: '$', display: false}},
                {{left: '\\\\(', right: '\\\\)', display: false}}
              ],
              throwOnError: false,
              ignoredTags: ['script', 'noscript', 'style', 'textarea', 'pre', 'code']
            }});
          }} catch (e) {{}}
        }}
        function esc(s) {{
          return String(s||'').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;').replace(/'/g,'&#x27;');
        }}
        function renderHistoryRows(versions, activeVer) {{
          var tbody = document.getElementById('paper-history-body');
          var cntEl = document.getElementById('paper-history-count');
          if (!tbody || !versions || !versions.length) return;
          var latestV = versions[0].version;
          if (cntEl) cntEl.textContent = '(' + versions.length + ' version' + (versions.length === 1 ? '' : 's') + ')';
          tbody.innerHTML = versions.map(function(item){{
            var ver = item.version;
            var isLatest = (ver === latestV);
            var isActive = (activeVer === null && isLatest) || (activeVer === ver);
            var badge = isLatest ? '<span class="pill ok">latest</span>' : '<span class="pill">archived</span>';
            var activeTag = isActive ? ' <span class="pill state-running">viewing</span>' : '';
            var ts = esc((item.created_at || '').slice(0, 19).replace('T', ' ')) || '-';
            var href = isLatest ? '/paper' : ('/paper?v=' + ver);
            var dlHref = isLatest ? '/paper/download' : ('/paper/download?v=' + ver);
            var tUsed = Number(item.turns_used || 0);
            var tMax = Number(item.max_turns || 0);
            var loopsStr = (tUsed > 0 && tMax > 0) ? (tUsed + ' / ' + tMax) : (tUsed > 0 ? String(tUsed) : '\u2014');
            return '<tr data-paper-ver="'+ver+'" style="cursor:pointer" onclick="selectPaperVersion('+ver+', event)">'
              + '<td><b>v'+ver+'</b> '+badge+activeTag+'</td>'
              + '<td><a href="'+href+'" onclick="return selectPaperVersion('+ver+', event)" style="font-weight:600">'+esc(item.title||'Research Paper')+'</a></td>'
              + '<td>'+(item.verified_tasks||0)+'</td>'
              + '<td><code>'+loopsStr+'</code></td>'
              + '<td>'+Number(item.length||0).toLocaleString()+' chars</td>'
              + '<td><code>'+ts+'</code></td>'
              + '<td style="white-space:nowrap" onclick="event.stopPropagation()">'
              + '<a href="'+href+'" onclick="return selectPaperVersion('+ver+', event)" class="sw-btn" style="font-size:.78rem">View</a> '
              + '<a href="'+dlHref+'" class="sw-btn" style="font-size:.78rem">Download</a>'
              + '</td></tr>';
          }}).join('');
        }}
        function selectPaperVersion(ver, ev) {{
          if (ev) {{
            if (ev.metaKey || ev.ctrlKey || ev.shiftKey || ev.altKey) return true;
            ev.preventDefault();
          }}
          var apiUrl = (ver === null || ver === undefined) ? '/paper/api' : ('/paper/api?v=' + encodeURIComponent(ver));
          fetch(apiUrl).then(function(r){{ if (!r.ok) throw new Error('HTTP '+r.status); return r.json(); }}).then(function(d){{
            var isLatest = !!d.is_latest;
            VIEWING_OLD_PAPER = !isLatest;
            VIEWING_VERSION = isLatest ? null : d.version;
            var body = document.getElementById('paper-body');
            var empty = document.getElementById('paper-empty');
            var pill = document.getElementById('paper-pill');
            var dl = document.getElementById('paper-dl');
            var back = document.getElementById('paper-back-latest');
            if (empty) empty.style.display = 'none';
            if (body) {{
              body.style.display = 'block';
              body.innerHTML = d.paper_html || esc(d.paper || '');
              window._lastPaperMd = d.paper || '';
              renderPaperMath(body);
            }}
            if (pill) {{
              if (VIEWING_OLD_PAPER) {{ pill.className = 'pill'; pill.textContent = 'v' + d.version + ' (archived)'; }}
              else if (d.running) {{ pill.className = 'pill ok'; pill.textContent = 'generating...'; }}
              else if (d.error) {{ pill.className = 'pill bad'; pill.textContent = 'error'; }}
              else if (d.paper) {{ pill.className = 'pill ok'; pill.textContent = 'ready'; }}
            }}
            if (dl) {{
              dl.style.display = d.paper ? 'inline-block' : 'none';
              dl.href = VIEWING_OLD_PAPER ? ('/paper/download?v=' + d.version) : '/paper/download';
              dl.textContent = VIEWING_OLD_PAPER ? ('Download v' + d.version + ' (.md)') : 'Download Paper (.md)';
            }}
            if (back) back.style.display = VIEWING_OLD_PAPER ? 'inline-block' : 'none';
            renderHistoryRows(d.versions || [], VIEWING_VERSION);
            if (window.history && window.history.replaceState) {{
              window.history.replaceState(null, '', VIEWING_OLD_PAPER ? ('/paper?v=' + d.version) : '/paper');
            }}
            var card = document.getElementById('paper-card');
            if (card && card.scrollIntoView) card.scrollIntoView({{ behavior: 'smooth', block: 'start' }});
          }}).catch(function(){{
            window.location.href = (ver === null || ver === undefined) ? '/paper' : ('/paper?v=' + ver);
          }});
          return false;
        }}
        function pollPaper() {{
          fetch('/paper/api').then(r=>r.json()).then(d=>{{
            var pill = document.getElementById('paper-pill');
            var btn = document.getElementById('paper-gen-btn');
            var turnsInput = document.getElementById('paper-max-turns');
            var dl = document.getElementById('paper-dl');
            var logCard = document.getElementById('paper-log-card');
            var logBox = document.getElementById('paper-log');
            var liveMsg = document.getElementById('paper-live-msg');
            var body = document.getElementById('paper-body');
            var empty = document.getElementById('paper-empty');
            if (pill && !VIEWING_OLD_PAPER) {{
              if (d.running) {{ pill.className='pill ok'; pill.textContent='generating...'; }}
              else if (d.error) {{ pill.className='pill bad'; pill.textContent='error'; }}
              else if (d.paper) {{ pill.className='pill ok'; pill.textContent='ready'; }}
            }}
            if (turnsInput) {{
              turnsInput.disabled = !!d.running;
            }}
            if (btn) {{
              if (d.running) {{
                btn.disabled = true; btn.textContent = 'Generating paper...';
                btn.style.opacity = '0.6'; btn.style.cursor = 'wait';
              }} else {{
                btn.disabled = false; btn.textContent = d.paper ? 'Re-generate paper' : 'Create Research Paper';
                btn.style.opacity = '1'; btn.style.cursor = 'pointer';
              }}
            }}
            if (dl && d.paper && !VIEWING_OLD_PAPER) {{ dl.style.display = 'inline-block'; }}
            if (d.activity && d.activity.length > 0 && logCard && logBox) {{
              logCard.style.display = 'block';
              if (d.running && !logCard.open) logCard.open = true;
              logBox.innerHTML = d.activity.map(function(r){{
                return '<div class="line"><code>'+esc((r.ts||'').slice(11,19))+'</code> <b>'+esc(r.stage||'')+'</b> '+esc(r.message||'')+'</div>';
              }}).join('');
              logBox.scrollTop = logBox.scrollHeight;
            }}
            if (liveMsg) {{ liveMsg.textContent = d.running ? ('— ' + (d.message||'')) : ''; }}
            if (d.versions && d.versions.length) renderHistoryRows(d.versions, VIEWING_VERSION);
            if (!VIEWING_OLD_PAPER && d.paper && body && d.paper !== window._lastPaperMd) {{
              window._lastPaperMd = d.paper;
              if (empty) empty.style.display = 'none';
              body.style.display = 'block';
              if (d.paper_html) body.innerHTML = d.paper_html;
              else body.textContent = d.paper;
              renderPaperMath(body);
            }}
          }}).catch(function(){{}});
        }}
        document.addEventListener('DOMContentLoaded', function(){{
          renderPaperMath(document.getElementById('paper-body'));
        }});
        setInterval(pollPaper, 2000);
        </script>
        """
        return _base_html("report") + (
            f"{activity_card}"
            f"{history_card}"
            f"<div id='paper-card' class='sw-card'><div style='display:flex; justify-content:space-between; align-items:center; margin-bottom:.75rem; flex-wrap:wrap; gap:.5rem'>"
            f"<h1>Research Paper {pill}</h1>{actions}</div>{body}</div>"
        ) + _end_html(auto_refresh=False) + script

    @router.get("/paper/download")
    def paper_download(v: int | None = None) -> Response:
        if v is not None:
            ver_rec = store.get_paper_version(v)
            if not ver_rec:
                raise HTTPException(status_code=404, detail=f"Paper version v{v} not found")
            return _markdown_download(ver_rec["content"], f"paper-v{ver_rec['version']}.md")
        rs = store.get_run()
        if not rs.final_paper:
            raise HTTPException(status_code=404, detail="No research paper available yet")
        return _markdown_download(rs.final_paper, "paper.md")

    return router
