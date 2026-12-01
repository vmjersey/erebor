"""Final Report and Research Paper views, downloads, and generation triggers."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException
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


def _report_subtabs(active: str) -> str:
    rep_on = " data-active='on'" if active == "report" else ""
    pap_on = " data-active='on'" if active == "paper" else ""
    return (
        f"<div class='sw-card' style='display:flex; align-items:center; justify-content:space-between; gap:.75rem; flex-wrap:wrap; padding:.75rem 1.15rem'>"
        f"<div style='display:flex; gap:.35rem; align-items:center'>"
        f"<a class='sw-nav' href='/report'{rep_on}>Final Report</a>"
        f"<a class='sw-nav' href='/paper'{pap_on}>Research Paper</a>"
        f"</div>"
        f"<small class='dim'>Compiled deliverable report &amp; citation-audited research paper</small>"
        f"</div>"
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
        paper_btn = (
            " <a href='/paper' class='sw-btn'>View Research Paper</a> <form class='sw-form' method='post' action='/create-paper'><button class='sw-btn'>Re-create Paper</button></form>"
            if rs.final_paper
            else (
                " <form class='sw-form' method='post' action='/create-paper'><button class='sw-btn sw-btn-primary'>Create research paper</button></form>"
                if paper_runner.has_report_source(rs)
                else ""
            )
        )
        report_html = f"<article class='sw-prose'>{_render_md(rs.final_report)}</article>" if rs.final_report else body
        return _base_html("report") + (
            f"{_report_subtabs('report')}"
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
    def create_paper() -> RedirectResponse:
        if not paper_runner.has_live_llm():
            raise HTTPException(
                status_code=503,
                detail="No configured LLM API key on the daemon. Configure [llm] api_key in erebor.toml and restart the daemon.",
            )
        rs = store.get_run()
        report_text = paper_runner.resolve_report_text(rs)
        if not report_text.strip():
            raise HTTPException(status_code=400, detail="No final report available to create a research paper from.")
        paper_runner.start(rs, report_text)
        return RedirectResponse("/paper", status_code=303)

    @router.get("/paper/api")
    def paper_api() -> Response:
        rs = store.get_run()
        snap = paper_runner.snapshot()
        return _no_store_json(
            {
                "running": snap["running"],
                "stage": snap["stage"],
                "message": snap["message"],
                "error": snap["error"],
                "activity": snap["activity"],
                "paper": rs.final_paper or "",
                "paper_html": _render_md(rs.final_paper or ""),
            }
        )

    @router.get("/paper", response_class=HTMLResponse)
    def paper() -> str:
        rs = store.get_run()
        paper_md = rs.final_paper
        snap = paper_runner.snapshot()
        is_running = snap["running"]
        pill = (
            "<span id='paper-pill' class='pill ok'>generating...</span>"
            if is_running
            else (
                "<span id='paper-pill' class='pill bad'>error</span>"
                if snap["error"]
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
            if (paper_md or is_running or paper_runner.has_report_source(rs))
            else "<span class='dim'>Generate or publish a final report first</span>"
        )
        log_rows = "".join(
            f"<div class='line'><code>{_escape(r['ts'])[11:19]}</code> <b>{_escape(r['stage'])}</b> {_escape(r['message'])}</div>"
            for r in snap["activity"]
        ) or "<div class='sw-empty'>Click 'Create Research Paper' or 'Re-generate paper' to run the agentic loop.</div>"
        show_log = "block" if (is_running or snap["activity"]) else "none"
        activity_card = (
            f"<div id='paper-log-card' class='sw-card' style='display:{show_log}'>"
            f"<h3>Paper Agent Live Activity <small id='paper-live-msg'>{_escape(snap['message'])}</small></h3>"
            f"<div id='paper-log' class='view' style='max-height:240px'>{log_rows}</div></div>"
        )
        body = (
            f"<article id='paper-body' class='sw-prose'>{_render_md(paper_md or '')}</article>"
            if (paper_md or is_running)
            else "<div id='paper-empty' class='sw-empty'>No research paper generated yet. Click 'Create Research Paper' to compile the final report into a publication-grade paper.</div><article id='paper-body' class='sw-prose' style='display:none'></article>"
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
                btn.disabled = true; btn.textContent = 'Generating paper...';
                btn.style.opacity = '0.6'; btn.style.cursor = 'wait';
              } else {
                btn.disabled = false; btn.textContent = d.paper ? 'Re-generate paper' : 'Create Research Paper';
                btn.style.opacity = '1'; btn.style.cursor = 'pointer';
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
            if (d.paper && body && d.paper !== window._lastPaperMd) {
              window._lastPaperMd = d.paper;
              if (empty) empty.style.display = 'none';
              body.style.display = 'block';
              if (d.paper_html) body.innerHTML = d.paper_html;
              else body.textContent = d.paper;
            }
          }).catch(function(){});
        }
        setInterval(pollPaper, 2000);
        </script>
        """
        return _base_html("report") + (
            f"{_report_subtabs('paper')}"
            f"{activity_card}"
            f"<div class='sw-card'><div style='display:flex; justify-content:space-between; align-items:center; margin-bottom:.75rem; flex-wrap:wrap; gap:.5rem'>"
            f"<h1>Research Paper {pill}</h1>{actions}</div>{body}</div>"
        ) + _end_html() + script

    @router.get("/paper/download")
    def paper_download() -> Response:
        rs = store.get_run()
        if not rs.final_paper:
            raise HTTPException(status_code=404, detail="No research paper available yet")
        return _markdown_download(rs.final_paper, "paper.md")

    return router
