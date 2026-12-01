"""Agents overview and Orchestrator telemetry pages."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from fastapi import APIRouter
from fastapi.responses import HTMLResponse, Response

from ..context import DashboardContext
from ..rendering import (
    _activity_line,
    _agent_chip,
    _base_html,
    _diff_pill,
    _end_html,
    _escape,
    _fmt_dur,
    _no_store_json,
    _pill,
    _rel_time,
)


def build_agents_router(ctx: DashboardContext) -> APIRouter:
    router = APIRouter()
    store = ctx.store

    @router.get("/agents", response_class=HTMLResponse)
    def agents(status: str = "") -> str:
        now = datetime.now(timezone.utc)
        all_tasks_by_id = {t.id: t for t in store.get_tasks()}
        running_by_owner: dict[str, Any] = {}
        for rt in all_tasks_by_id.values():
            if rt.state == "running" and rt.lease_owner:
                running_by_owner[rt.lease_owner] = rt

        claim_stats = store.get_agent_claim_stats()
        all_agents = store.get_agents()
        working_cnt = sum(1 for a in all_agents if a.status == "working")
        idle_cnt = sum(1 for a in all_agents if a.status != "working" and a.agent_type != "orchestrator")

        status_filter = (status or "").strip().lower()
        shown = all_agents
        if status_filter == "working":
            shown = [a for a in all_agents if a.status == "working"]
        elif status_filter == "idle":
            shown = [a for a in all_agents if a.status != "working" and a.agent_type != "orchestrator"]

        def _sort_key(a) -> tuple[int, str, int]:
            if a.status == "working":
                return (0, "", a.id)
            if a.agent_type == "orchestrator":
                return (1, "", a.id)
            last_ts = claim_stats.get(a.name, {}).get("last_ts") or ""
            return (2, last_ts, -a.id)

        shown = sorted(shown, key=_sort_key)

        def _agent_card(a) -> str:
            is_orch = a.agent_type == "orchestrator"
            rt = running_by_owner.get(a.uid) or running_by_owner.get(a.name)
            is_working = a.status == "working" and rt is not None
            cstats = claim_stats.get(a.name, {})
            claims_n = int(cstats.get("claims") or 0)

            card_cls = "is-working" if is_working else ("is-orch" if is_orch else "")
            pulse = "<span class='sw-pulse'></span>" if is_working else ""
            role_chip = _agent_chip(a.current_type or a.agent_type)
            claims_pill = f"<span class='pill state-queued'>{claims_n} claimed</span>" if claims_n and not is_orch else ""
            meta_right = (
                f"<div style='display:flex; gap:.45rem; align-items:center; flex-wrap:wrap; font-size:.78rem; color:var(--muted)'>"
                f"{claims_pill}"
                f"<span>PID {a.pid or '-'}</span>"
                f"<span>&middot; {_escape(a.hostname) or '-'}</span>"
                f"<span>&middot; <code>{_escape(a.uid[:8]) or '-'}</code></span>"
                f"</div>"
            )

            if is_working and rt is not None:
                elapsed_s = 0
                if rt.updated_at:
                    try:
                        elapsed_s = max(0, int((now - datetime.fromisoformat(rt.updated_at)).total_seconds()))
                    except (TypeError, ValueError):
                        pass
                lease_html = ""
                if rt.lease_until:
                    try:
                        rem_s = int((datetime.fromisoformat(rt.lease_until) - now).total_seconds())
                        if rem_s <= 0:
                            lease_html = "<span class='pill bad'>lease expired</span>"
                        elif rem_s < 45:
                            lease_html = f"<span class='pill state-completed'>lease {_fmt_dur(rem_s)}</span>"
                        else:
                            lease_html = f"<span class='dim'>lease {_fmt_dur(rem_s)} left</span>"
                    except (TypeError, ValueError):
                        pass

                tusage = store.get_task_usage(rt.id)
                tok_tot = sum(int(u.get("tokens_in") or 0) + int(u.get("tokens_out") or 0) for u in tusage)
                cost_tot = sum(float(u.get("cost") or 0.0) for u in tusage)
                models = [str(u.get("model")) for u in tusage if u.get("model")]
                model_label = models[-1] if models else (cstats.get("last_model") or "")
                usage_bits = []
                if model_label:
                    usage_bits.append(f"<b>{_escape(model_label)}</b>")
                if tok_tot > 0:
                    usage_bits.append(f"{tok_tot:,} tok")
                if cost_tot > 0:
                    usage_bits.append(f"${cost_tot:.4f}")
                usage_line = (
                    f"<div style='font-size:.8rem; color:var(--muted); margin-top:.3rem'>{' &middot; '.join(usage_bits)}</div>"
                    if usage_bits
                    else ""
                )

                acts = store.get_activity(rt.id)
                recent_acts = list(reversed(acts[-6:]))
                if recent_acts:
                    latest = recent_acts[0]
                    latest_banner = (
                        f"<div style='margin-top:.45rem; font-size:.84rem'>"
                        f"<span class='dim'>Now:</span> {_activity_line(latest)}</div>"
                    )
                    older_lines = "".join(_activity_line(x) for x in recent_acts[1:])
                    feed_html = f"<div class='sw-agent-feed'>{older_lines}</div>" if older_lines else ""
                else:
                    latest_banner = "<div class='dim' style='margin-top:.35rem; font-size:.82rem'>Claimed — waiting for first activity event...</div>"
                    feed_html = ""

                body_html = (
                    f"<div class='sw-agent-task'>"
                    f"<div style='display:flex; justify-content:space-between; align-items:center; gap:.5rem; flex-wrap:wrap'>"
                    f"<div><a href='/task/{rt.id}' style='font-weight:600'>#{rt.id} {_escape(rt.title)}</a> {_diff_pill(rt.difficulty)}</div>"
                    f"<div style='display:flex; gap:.5rem; align-items:center; font-size:.8rem'>"
                    f"<span class='dim'>running {_fmt_dur(elapsed_s)}</span>{lease_html}</div>"
                    f"</div>"
                    f"{usage_line}"
                    f"{latest_banner}"
                    f"</div>"
                    f"{feed_html}"
                )
                foot_action = f"<a href='/task/{rt.id}' class='sw-btn' style='font-size:.76rem; padding:.18rem .5rem'>Inspect task &rarr;</a>"
            elif is_orch:
                hb_html = _rel_time(a.last_seen) if a.last_seen else "<span class='dim'>-</span>"
                body_html = (
                    f"<div class='sw-agent-task'>"
                    f"<div><b>Current action:</b> {_escape(a.status_message or 'monitoring queue')}</div>"
                    f"<div style='font-size:.8rem; color:var(--muted); margin-top:.25rem'>Last heartbeat: {hb_html}</div>"
                    f"</div>"
                )
                foot_action = "<a href='/orchestrator' class='sw-btn' style='font-size:.76rem; padding:.18rem .5rem'>Orchestrator log &rarr;</a>"
            else:
                last_tid = cstats.get("last_task_id")
                last_task = all_tasks_by_id.get(last_tid) if last_tid is not None else None
                if last_tid is not None:
                    lt_title = (last_task.title if last_task else None) or cstats.get("last_task_title") or f"Task #{last_tid}"
                    lt_state = _pill(last_task.state) if last_task else ""
                    body_html = (
                        f"<div class='sw-agent-task'>"
                        f"<div style='font-size:.82rem; color:var(--muted)'>Idle &middot; last worked {_rel_time(cstats.get('last_ts'))}</div>"
                        f"<div style='margin-top:.25rem'><a href='/task/{last_tid}'>#{last_tid} {_escape(lt_title)}</a> {lt_state}</div>"
                        f"</div>"
                    )
                else:
                    body_html = "<div class='sw-agent-task'><span class='dim'>Idle &mdash; waiting for ready queued tasks</span></div>"
                foot_action = ""

            return (
                f"<div class='sw-card sw-agent-card {card_cls}'>"
                f"<div class='sw-agent-head'>"
                f"<div style='display:flex; align-items:center; gap:.45rem; flex-wrap:wrap'>"
                f"{pulse}<b style='font-size:1rem'>{_escape(a.name)}</b> {_pill(a.status)} {role_chip}</div>"
                f"{meta_right}</div>"
                f"{body_html}"
                f"<div class='sw-agent-foot'>"
                f"<span title='{_escape(a.workdir or '')}'><code>{_escape(a.workdir or '-')}</code> &middot; registered {_rel_time(a.created_at)}</span>"
                f"{foot_action}</div>"
                f"</div>"
            )

        kpi_strip = (
            f"<div class='sw-kpi-grid'>"
            f"<div class='sw-card sw-kpi' style='margin:0'><div class='sw-stat-label'>Total Agents</div><div class='sw-stat-value'>{len(all_agents)}</div><small>registered harnesses</small></div>"
            f"<div class='sw-card sw-kpi kpi-ok' style='margin:0'><div class='sw-stat-label'>Working</div><div class='sw-stat-value ok'>{working_cnt}</div><small>currently executing tasks</small></div>"
            f"<div class='sw-card sw-kpi' style='margin:0'><div class='sw-stat-label'>Idle</div><div class='sw-stat-value'>{idle_cnt}</div><small>ready for work</small></div>"
            f"<div class='sw-card sw-kpi kpi-gold' style='margin:0'><div class='sw-stat-label'>Active Leases</div><div class='sw-stat-value'>{len(running_by_owner)}</div><small>running task leases</small></div>"
            f"</div>"
        )
        filter_links = (
            f"<div class='sw-fields'>"
            f"<a href='/agents' class='sw-btn{' sw-btn-primary' if not status_filter else ''}'>All ({len(all_agents)})</a>"
            f"<a href='/agents?status=working' class='sw-btn{' sw-btn-primary' if status_filter == 'working' else ''}'>Working ({working_cnt})</a>"
            f"<a href='/agents?status=idle' class='sw-btn{' sw-btn-primary' if status_filter == 'idle' else ''}'>Idle ({idle_cnt})</a>"
            f"</div>"
        )
        cards_html = (
            f"<div class='sw-agent-grid'>{''.join(_agent_card(a) for a in shown)}</div>"
            if shown
            else "<div class='sw-card'><p class='sw-empty'>No matching agents registered yet.</p></div>"
        )
        return _base_html("agents") + (
            f"<div class='sw-card' style='display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:.75rem'>"
            f"<h1 style='margin:0'>Agents <small>({len(shown)} shown)</small></h1>{filter_links}</div>"
            f"{kpi_strip}"
            f"{cards_html}"
        ) + _end_html()

    def _orch_summary() -> dict[str, Any]:
        run_state = store.get_run()
        return {
            "agent": store.get_orchestrator(stale_seconds=ctx.orchestrator_stale_seconds),
            "activity": store.get_orchestrator_activity(limit=200),
            "run": {
                "status": run_state.status,
                "question": run_state.question,
            },
        }

    @router.get("/orchestrator", response_class=HTMLResponse)
    def orchestrator() -> str:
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
            f"<p><b>Last heartbeat:</b> {_rel_time(last_seen)}</p>"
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
          }).catch(function(){});
        }
        setInterval(refresh, 5000);
        </script>
        """

    @router.get("/orchestrator/api")
    def orchestrator_api() -> Response:
        return _no_store_json(_orch_summary())

    return router
