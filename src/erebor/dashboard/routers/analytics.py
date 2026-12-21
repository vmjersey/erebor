"""Run Analytics & Usage dashboard page."""
from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter
from fastapi.responses import HTMLResponse, RedirectResponse

from ..context import DashboardContext
from ..rendering import (
    AGENT_TYPE_COLORS,
    STATE_COLORS,
    _agent_chip,
    _base_html,
    _diff_pill,
    _empty_row,
    _end_html,
    _escape,
    _fmt_dur,
    _pill,
    _rel_time,
    _svg_donut,
)

_FALLBACK_PALETTE = ("#38bdf8", "#e6b74c", "#4ade80", "#c084fc", "#f97316", "#f472b6", "#22d3ee")

_DAEMON_CATEGORY_META: dict[str, tuple[str, str]] = {
    "kg": ("KG Extraction", "#a855f7"),
    "paper": ("Paper Generation", "#14b8a6"),
    "embeddings": ("Embeddings", "#38bdf8"),
    "other": ("Other", "#94a3b8"),
}


def _kpi_card(label: str, value_html: str, sub_html: str, tip: str, *, tone: str = "", value_cls: str = "") -> str:
    """Render a KPI card with a hover tooltip explaining the metric and formula."""
    card_cls = f"sw-card sw-kpi {tone}".strip()
    val_cls = f"sw-stat-value {value_cls}".strip()
    esc_tip = _escape(tip)
    return (
        f"<div class='{card_cls}' style='margin:0' data-tooltip='{esc_tip}' title='{esc_tip}'>"
        f"<div class='sw-stat-label'>{label}</div>"
        f"<div class='{val_cls}'>{value_html}</div>"
        f"{sub_html}"
        "</div>"
    )


def _card_head(title_html: str, tip: str, *, interactive: bool = True) -> str:
    """Render a card title bar with a hover `?` badge explaining the card and calculation."""
    esc_tip = _escape(tip)
    if interactive:
        return (
            f"<div class='sw-card-head' data-tooltip='{esc_tip}' title='{esc_tip}'>"
            f"<h3>{title_html}</h3>"
            f"<span class='sw-help' tabindex='0' aria-label='{esc_tip}'>?</span>"
            "</div>"
        )
    return (
        "<div class='sw-card-head'>"
        f"<h3>{title_html}</h3>"
        f"<span class='sw-help' tabindex='0' aria-label='{esc_tip}'>?</span>"
        "</div>"
    )


def build_analytics_router(ctx: DashboardContext) -> APIRouter:
    router = APIRouter()
    store = ctx.store
    budget = ctx.budget

    @router.get("/usage")
    def usage_redirect() -> RedirectResponse:
        return RedirectResponse("/analytics", status_code=307)

    @router.get("/analytics", response_class=HTMLResponse)
    def analytics() -> str:
        c = store.get_counters()
        tin = int(c.get("tokens_in", 0))
        tout = int(c.get("tokens_out", 0))
        tot_tokens = tin + tout
        total_cost = float(c.get("cost", 0.0)) or 0.0

        max_tok = int(getattr(getattr(budget, "caps", None), "max_tokens", 0) or 0)
        max_money = float(getattr(getattr(budget, "caps", None), "max_money", 0.0) or 0.0)

        def _gauge(used: float, cap: float, unit_label: str) -> str:
            if cap <= 0:
                return "<small>no budget cap</small>"
            pct = min(100.0, 100.0 * used / cap)
            gcls = "bad" if pct >= 90 else ("warn" if pct >= 70 else "")
            return (
                f"<small>{unit_label} ({pct:.1f}%)</small>"
                f"<div class='sw-gauge'><div class='sw-gauge-fill {gcls}' style='width:{pct:.1f}%'></div></div>"
            )

        daemon_usage_rows = store.get_daemon_usage() if hasattr(store, "get_daemon_usage") else []
        daemon_by_cat = store.get_daemon_usage_by_category() if hasattr(store, "get_daemon_usage_by_category") else []
        daemon_tin = sum(int(r.get("tokens_in", 0)) for r in daemon_usage_rows)
        daemon_tout = sum(int(r.get("tokens_out", 0)) for r in daemon_usage_rows)
        daemon_cost = sum(float(r.get("cost", 0.0)) for r in daemon_usage_rows)
        daemon_calls = sum(int(r.get("calls", 0)) for r in daemon_usage_rows)
        daemon_share_pct = (100.0 * daemon_cost / total_cost) if total_cost > 1e-9 else 0.0

        usage_kpi_cards = (
            "<div class='sw-kpi-grid'>"
            + _kpi_card(
                "Total tokens in",
                f"{tin:,}",
                "<small>prompt / input</small>",
                "Total prompt/input tokens across the entire run (worker tasks, orchestrator LLM calls, and daemon KG/embeddings/paper calls), summed from persistent run counters.",
            )
            + _kpi_card(
                "Total tokens out",
                f"{tout:,}",
                "<small>completion / output</small>",
                "Total completion/output tokens across the entire run (worker tasks, orchestrator LLM calls, and daemon KG/paper calls), summed from persistent run counters.",
            )
            + _kpi_card(
                "Total tokens",
                f"{tot_tokens:,}",
                _gauge(tot_tokens, max_tok, f"cap {max_tok:,}"),
                "Combined run tokens (tokens_in + tokens_out) across all processes, compared against [budget].max_tokens when a token cap is configured.",
                tone="kpi-ok",
            )
            + _kpi_card(
                "Total cost",
                f"${total_cost:.4f}",
                _gauge(total_cost, max_money, f"cap ${max_money:.2f}"),
                "Total run spend in USD across all models and processes (worker tasks + orchestrator + daemon), summed from provider costs or [pricing.*] estimates and compared against [budget].max_money.",
                tone="kpi-gold",
            )
            + _kpi_card(
                "Daemon spend",
                f"${daemon_cost:.4f}",
                f"<small>{daemon_share_pct:.1f}% of total &middot; {daemon_tin + daemon_tout:,} tok</small>",
                "LLM and embedding spend incurred directly by the daemon process (KG extraction, paper generation, and ChromaDB embeddings). Share % = daemon_cost / total_cost.",
            )
            + "</div>"
        )

        per = store.get_model_usage()
        sorted_models = sorted(per.items(), key=lambda kv: -kv[1].get("cost", 0))
        max_m_cost = max((float(d.get("cost", 0.0)) for d in per.values()), default=0.0) or 1.0
        model_slices = [
            (m, float(d.get("cost", 0.0)), _FALLBACK_PALETTE[i % len(_FALLBACK_PALETTE)], f"${float(d.get('cost', 0.0)):.4f}")
            for i, (m, d) in enumerate(sorted_models)
        ]
        model_share_tip = (
            "Share of total run USD cost incurred by each model across all processes (workers, orchestrator, and daemon), "
            "reconstructed from per-model run counters (cost.<model>)."
        )
        model_chart = (
            f"<div class='sw-card sw-chart-card' data-tooltip='{_escape(model_share_tip)}' title='{_escape(model_share_tip)}'>"
            f"{_card_head('Cost Share by Model', model_share_tip, interactive=False)}"
            f"{_svg_donut(model_slices, f'${total_cost:.4f}', f'{len(sorted_models)} models')}</div>"
            if any(v > 0 for _, v, _, _ in model_slices)
            else ""
        )
        model_rows = "".join(
            f"<tr><td><b>{_escape(m)}</b></td><td>{int(d.get('tokens_in', 0)):,}</td><td>{int(d.get('tokens_out', 0)):,}</td>"
            f"<td><div class='sw-hbar-wrap'><span>${float(d.get('cost', 0)):.4f}</span>"
            f"<div class='sw-hbar'><div class='sw-hbar-fill gold' style='width:{min(100.0, 100.0 * float(d.get('cost', 0)) / max_m_cost):.1f}%'></div></div></div></td></tr>"
            for m, d in sorted_models
        ) or _empty_row(4)
        model_breakdown = (
            "<div class='sw-card'>"
            + _card_head(
                "By model",
                "Run-wide input tokens, output tokens, and USD cost per model across workers, orchestrator, and daemon (from persisted per-model counters).",
            )
            + "<div class='sw-table-wrap'><table><thead><tr><th>Model</th><th>Tokens in</th><th>Tokens out</th><th>Cost</th></tr></thead>"
            f"<tbody>{model_rows}</tbody></table></div></div>"
            if per
            else ""
        )

        model_task_stats = store.get_model_task_stats() if hasattr(store, "get_model_task_stats") else []
        tot_model_solved = sum(int(m["verified"]) for m in model_task_stats)
        solved_rows_list: list[str] = []
        for ms in model_task_stats:
            m_ver = int(ms["verified"])
            m_fail = int(ms["failed"])
            m_tot = int(ms["total"])
            m_fp = int(ms["first_pass"])
            m_judged = m_ver + m_fail
            share_pct = (100.0 * m_ver / tot_model_solved) if tot_model_solved else 0.0
            ver_rate = f"{(100.0 * m_ver / m_judged):.0f}%" if m_judged else "-"
            fp_rate = f"{(100.0 * m_fp / m_ver):.0f}%" if m_ver else "-"
            solved_rows_list.append(
                f"<tr><td><b>{_escape(ms['model'])}</b></td>"
                f"<td><div class='sw-hbar-wrap'><span><b>{m_ver}</b></span>"
                f"<div class='sw-hbar'><div class='sw-hbar-fill ok' style='width:{share_pct:.1f}%'></div></div></div></td>"
                f"<td>{share_pct:.0f}%</td><td>{m_fail}</td><td>{ver_rate}</td><td>{fp_rate}</td>"
                f"<td>{m_tot}</td><td>${float(ms['cost']):.4f}</td></tr>"
            )
        model_solved_card = (
            "<div class='sw-card'>"
            + _card_head(
                "Tasks Solved by Model",
                "Task outcomes attributed to the model from each task's latest claim event (falling back to highest-token model in task_usage). Share = model verified / all verified; Verify Rate = verified / (verified + failed); 1st-Pass Rate = zero-requeue verified / verified; Attributed Cost = sum of task_usage.cost billed to that model.",
            )
            + "<div class='sw-table-wrap'><table><thead><tr>"
            "<th>Model</th><th>Solved (Verified)</th><th>Share</th><th>Failed</th>"
            "<th>Verify Rate</th><th>1st-Pass Rate</th><th>Total Tasks</th><th>Attributed Cost</th>"
            f"</tr></thead><tbody>{''.join(solved_rows_list)}</tbody></table></div></div>"
            if solved_rows_list
            else ""
        )

        fp_model_rows_list: list[str] = []
        fp_sorted_models = sorted(
            model_task_stats,
            key=lambda m: (
                -(int(m["first_pass"]) / max(1, int(m["verified"]) + int(m["failed"]))),
                -int(m["first_pass"]),
                m["model"],
            ),
        )
        for ms in fp_sorted_models:
            m_ver = int(ms["verified"])
            m_fail = int(ms["failed"])
            m_fp = int(ms["first_pass"])
            m_retried = max(0, m_ver - m_fp)
            m_judged = m_ver + m_fail
            if m_judged == 0:
                continue
            fp_ver_pct = (100.0 * m_fp / m_ver) if m_ver else 0.0
            fp_judged_pct = 100.0 * m_fp / m_judged
            bar_cls = "ok" if fp_judged_pct >= 70.0 else ("gold" if fp_judged_pct >= 45.0 else "bad")
            fp_ver_cell = f"{fp_ver_pct:.1f}%" if m_ver else "-"
            fp_model_rows_list.append(
                f"<tr><td><b>{_escape(ms['model'])}</b></td>"
                f"<td><div class='sw-hbar-wrap'><span><b>{fp_judged_pct:.1f}%</b></span>"
                f"<div class='sw-hbar'><div class='sw-hbar-fill {bar_cls}' style='width:{min(100.0, fp_judged_pct):.1f}%'></div></div></div></td>"
                f"<td>{fp_ver_cell}</td>"
                f"<td>{m_fp}</td><td>{m_retried}</td><td>{m_fail}</td><td>{m_judged}</td></tr>"
            )
        model_first_pass_card = (
            "<div class='sw-card'>"
            + _card_head(
                "First-Pass Rate by Model",
                "How often each attributed model passes verification on the first attempt (requeue_count = 0). 1st-Pass (of Judged) = first_pass / (verified + failed); 1st-Pass (of Verified) = first_pass / verified.",
            )
            + "<p class='dim' style='margin-top:0'>Zero-requeue verified tasks as a share of all judged (verified + failed) and verified tasks per model.</p>"
            "<div class='sw-table-wrap'><table><thead><tr>"
            "<th>Model</th><th>1st-Pass (of Judged)</th><th>1st-Pass (of Verified)</th>"
            "<th>1st-Pass Verified</th><th>Retried Verified</th><th>Failed</th><th>Judged</th>"
            f"</tr></thead><tbody>{''.join(fp_model_rows_list)}</tbody></table></div></div>"
            if fp_model_rows_list
            else ""
        )

        all_tasks = store.get_tasks()
        task_by_id = {t.id: t for t in all_tasks}
        by_task_rows = store.get_usage_by_task()
        by_task_usage = {int(u["task_id"]): u for u in by_task_rows}
        max_t_cost = max((float(u.get("cost", 0.0)) for u in by_task_rows), default=0.0) or 1.0
        task_usage_rows = "".join(
            f"<tr><td><a href='/task/{u['task_id']}'>#{u['task_id']} {_escape(getattr(task_by_id.get(u['task_id']), 'title', '') or '')}</a></td>"
            f"<td>{int(u['tokens_in']):,}</td><td>{int(u['tokens_out']):,}</td>"
            f"<td><div class='sw-hbar-wrap'><span>${float(u['cost']):.4f}</span>"
            f"<div class='sw-hbar'><div class='sw-hbar-fill' style='width:{min(100.0, 100.0 * float(u['cost']) / max_t_cost):.1f}%'></div></div></div></td></tr>"
            for u in by_task_rows
        ) or _empty_row(4)
        by_task_card = (
            "<div class='sw-card'>"
            + _card_head(
                "By task",
                "Worker LLM input/output tokens and USD cost per task, summed across all attempts and models in task_usage (excludes orchestrator verification/planning and daemon KG/embedding overhead).",
            )
            + "<div class='sw-table-wrap'><table><thead><tr><th>Task</th><th>Tokens in</th><th>Tokens out</th><th>Cost</th></tr></thead>"
            f"<tbody>{task_usage_rows}</tbody></table></div></div>"
            if by_task_rows
            else ""
        )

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

        task_attributed_cost = sum(d["cost"] for d in by_type.values())
        kg_daemon_rows = [r for r in daemon_usage_rows if str(r.get("category") or "") == "kg"]
        kg_cost = sum(float(r.get("cost", 0.0)) for r in kg_daemon_rows)
        kg_calls = sum(int(r.get("calls", 0)) for r in kg_daemon_rows)
        other_daemon_cost = max(0.0, daemon_cost - kg_cost)
        orch_cost = max(0.0, float(total_cost) - task_attributed_cost - daemon_cost)
        if kg_cost > 1e-6 or kg_calls > 0:
            by_type["kg"] = {
                "total": 0,
                "verified": 0,
                "first_pass": 0,
                "failed": 0,
                "requeues": 0,
                "cost": kg_cost,
            }
        if other_daemon_cost > 1e-6:
            by_type["daemon"] = {
                "total": 0,
                "verified": 0,
                "first_pass": 0,
                "failed": 0,
                "requeues": 0,
                "cost": other_daemon_cost,
            }
        if orch_cost > 1e-6:
            by_type["orchestrator"] = {
                "total": 0,
                "verified": 0,
                "first_pass": 0,
                "failed": 0,
                "requeues": 0,
                "cost": orch_cost,
            }

        max_d_cost = max((float(r.get("cost", 0.0)) for r in daemon_usage_rows), default=0.0) or 1.0
        daemon_table_rows = "".join(
            (
                f"<tr><td><b>{_escape(_DAEMON_CATEGORY_META.get(str(r.get('category') or ''), (str(r.get('category') or 'Other').title(), '#94a3b8'))[0])}</b></td>"
                f"<td><code>{_escape(str(r.get('model') or '-'))}</code></td>"
                f"<td>{int(r.get('calls', 0)):,}</td>"
                f"<td>{int(r.get('tokens_in', 0)):,}</td>"
                f"<td>{int(r.get('tokens_out', 0)):,}</td>"
                f"<td><div class='sw-hbar-wrap'><span>${float(r.get('cost', 0.0)):.4f}</span>"
                f"<div class='sw-hbar'><div class='sw-hbar-fill gold' style='width:{min(100.0, 100.0 * float(r.get('cost', 0.0)) / max_d_cost):.1f}%'></div></div></div></td>"
                f"<td>{(100.0 * float(r.get('cost', 0.0)) / daemon_cost):.1f}%</td></tr>"
                if daemon_cost > 1e-9
                else f"<tr><td><b>{_escape(_DAEMON_CATEGORY_META.get(str(r.get('category') or ''), (str(r.get('category') or 'Other').title(), '#94a3b8'))[0])}</b></td>"
                f"<td><code>{_escape(str(r.get('model') or '-'))}</code></td>"
                f"<td>{int(r.get('calls', 0)):,}</td>"
                f"<td>{int(r.get('tokens_in', 0)):,}</td>"
                f"<td>{int(r.get('tokens_out', 0)):,}</td>"
                f"<td>$0.0000</td><td>-</td></tr>"
            )
            for r in daemon_usage_rows
        ) or _empty_row(7)
        daemon_slices = [
            (
                _DAEMON_CATEGORY_META.get(str(c_row.get("category") or ""), (str(c_row.get("category") or "Other").title(), _FALLBACK_PALETTE[i % len(_FALLBACK_PALETTE)]))[0],
                float(c_row.get("cost", 0.0)),
                _DAEMON_CATEGORY_META.get(str(c_row.get("category") or ""), ("", _FALLBACK_PALETTE[i % len(_FALLBACK_PALETTE)]))[1],
                f"${float(c_row.get('cost', 0.0)):.4f}",
            )
            for i, c_row in enumerate(daemon_by_cat)
            if float(c_row.get("cost", 0.0)) > 0
        ]
        daemon_donut_html = (
            f"<div style='margin-bottom:12px'>{_svg_donut(daemon_slices, f'${daemon_cost:.4f}', f'{daemon_share_pct:.1f}% of run')}</div>"
            if daemon_slices
            else ""
        )
        daemon_summary_line = (
            f"<p class='dim' style='margin-top:0'><b>${daemon_cost:.4f}</b> ({daemon_share_pct:.1f}% of total run cost) "
            f"&middot; {daemon_tin:,} tokens in / {daemon_tout:,} tokens out &middot; {daemon_calls:,} calls across KG extraction, paper generation, and embeddings.</p>"
            if daemon_usage_rows
            else "<p class='dim' style='margin-top:0'>No daemon LLM or embedding spend recorded yet (tracks KG extraction, paper generation, and embeddings).</p>"
        )
        daemon_spend_card = (
            "<div class='sw-card'>"
            + _card_head(
                "Daemon Spend Breakdown",
                "Daemon-internal LLM and embedding cost split by component (Paper Generation, KG Extraction, Embeddings) and model from daemon_usage. Daemon Share % = row_cost / total_daemon_cost.",
            )
            + f"{daemon_summary_line}"
            f"{daemon_donut_html}"
            "<div class='sw-table-wrap'><table><thead><tr>"
            "<th>Component</th><th>Model</th><th>Calls</th><th>Tokens in</th><th>Tokens out</th><th>Cost</th><th>Daemon Share</th>"
            f"</tr></thead><tbody>{daemon_table_rows}</tbody></table></div></div>"
        )

        max_type_cost = max((d["cost"] for d in by_type.values()), default=0.0) or 1.0
        type_rows_list: list[str] = []
        for at, d in sorted(by_type.items(), key=lambda kv: (-kv[1]["total"], -kv[1]["cost"], kv[0])):
            fp_cell = (
                f"<div class='sw-hbar-wrap'><span>{(100.0 * d['first_pass'] / d['verified']):.0f}%</span>"
                f"<div class='sw-hbar'><div class='sw-hbar-fill ok' style='width:{100.0 * d['first_pass'] / d['verified']:.1f}%'></div></div></div>"
                if d["verified"]
                else "-"
            )
            avg_rq_cell = f"{(d['requeues'] / d['total']):.2f}" if d["total"] else "-"
            tot_cell = str(d["total"]) if d["total"] else "-"
            ver_cell = str(d["verified"]) if d["total"] else "-"
            fail_cell = str(d["failed"]) if d["total"] else "-"
            type_rows_list.append(
                f"<tr><td>{_agent_chip(at) if at != '(unassigned)' else _escape(at)}</td>"
                f"<td>{tot_cell}</td><td>{ver_cell}</td><td>{fail_cell}</td>"
                f"<td>{fp_cell}</td><td>{avg_rq_cell}</td>"
                f"<td><div class='sw-hbar-wrap'><span>${d['cost']:.4f}</span>"
                f"<div class='sw-hbar'><div class='sw-hbar-fill gold' style='width:{min(100.0, 100.0 * d['cost'] / max_type_cost):.1f}%'></div></div></div></td></tr>"
            )
        type_rows = "".join(type_rows_list) or _empty_row(7)

        skill_usage = store.get_skill_usage() if hasattr(store, "get_skill_usage") else []
        skill_rows_list: list[str] = []
        for su in skill_usage:
            tids = su["task_ids"]
            stasks = [task_by_id[tid] for tid in tids if tid in task_by_id]
            s_total = len(stasks)
            s_ver = sum(1 for t in stasks if t.state == "verified")
            s_fail = sum(1 for t in stasks if t.state == "failed")
            s_fp = sum(1 for t in stasks if t.state == "verified" and (t.requeue_count or 0) == 0)
            s_judged = s_ver + s_fail
            s_ver_rate = f"{(100.0 * s_ver / s_judged):.0f}%" if s_judged else "-"
            s_fp_rate = f"{(100.0 * s_fp / s_ver):.0f}%" if s_ver else "-"
            s_avg_req = (sum(int(t.requeue_count or 0) for t in stasks) / s_total) if s_total else 0.0
            s_cost = sum(float(by_task_usage.get(tid, {}).get("cost", 0.0)) for tid in tids)
            skill_rows_list.append(
                f"<tr><td><code>{_escape(su['skill'])}</code></td><td>{su['loads']}</td><td>{s_total}</td>"
                f"<td>{s_ver}</td><td>{s_fail}</td><td>{s_ver_rate}</td><td>{s_fp_rate}</td>"
                f"<td>{s_avg_req:.2f}</td><td>${s_cost:.4f}</td></tr>"
            )
        skill_card = (
            "<div class='sw-card'>"
            + _card_head(
                "Skill Effectiveness (On-Demand <code>load_skill</code>)",
                "Verification efficiency across tasks that called load_skill(name). Verify Rate = verified / (verified + failed); 1st-Pass Rate = zero-requeue verified / verified; Attributed Cost = sum of task_usage.cost on tasks that loaded each skill.",
            )
            + "<div class='sw-table-wrap'><table><thead><tr>"
            "<th>Skill</th><th>Loads</th><th>Tasks</th><th>Verified</th><th>Failed</th>"
            "<th>Verify Rate</th><th>1st-Pass Rate</th><th>Avg Requeues</th><th>Attributed Cost</th>"
            f"</tr></thead><tbody>{''.join(skill_rows_list)}</tbody></table></div></div>"
            if skill_rows_list
            else ""
        )

        # On-demand skill adoption breakdown (overall, by model, by agent type, by difficulty)
        skills_per_task: dict[int, set[str]] = {}
        for su in skill_usage:
            sname = str(su["skill"])
            for tid in su["task_ids"]:
                skills_per_task.setdefault(int(tid), set()).add(sname)

        active_tasks_for_skills = [t for t in all_tasks if t.state != "removed"]
        n_active_tasks = len(active_tasks_for_skills)
        n_any_skill = sum(1 for t in active_tasks_for_skills if len(skills_per_task.get(t.id, ())) >= 1)
        n_multi_skill = sum(1 for t in active_tasks_for_skills if len(skills_per_task.get(t.id, ())) >= 2)
        pct_any_all = (100.0 * n_any_skill / n_active_tasks) if n_active_tasks else 0.0
        pct_multi_all = (100.0 * n_multi_skill / n_active_tasks) if n_active_tasks else 0.0

        def _adopt_bar(pct: float) -> str:
            return (
                f"<div class='sw-hbar-wrap'><span>{pct:.1f}%</span>"
                f"<div class='sw-hbar'><div class='sw-hbar-fill ok' style='width:{min(100.0, pct):.1f}%'></div></div></div>"
            )

        skill_model_rows_list: list[str] = []
        for ms in sorted(model_task_stats, key=lambda x: (-int(x.get("skill_tasks", 0)), -int(x["total"]), x["model"])):
            m_tot = int(ms["total"])
            m_any = int(ms.get("skill_tasks", 0))
            m_mul = int(ms.get("multi_skill_tasks", 0))
            m_pct = (100.0 * m_any / m_tot) if m_tot else 0.0
            skill_model_rows_list.append(
                f"<tr><td><b>{_escape(ms['model'])}</b></td><td>{m_tot}</td><td>{m_any}</td><td>{m_mul}</td>"
                f"<td>{_adopt_bar(m_pct)}</td></tr>"
            )

        skill_by_type: dict[str, dict[str, int]] = {}
        skill_by_diff: dict[str, dict[str, int]] = {
            d: {"total": 0, "any": 0, "multi": 0} for d in ("easy", "medium", "hard")
        }
        for t in active_tasks_for_skills:
            ns = len(skills_per_task.get(t.id, ()))
            at = t.required_agent_type or "(unassigned)"
            ar = skill_by_type.setdefault(at, {"total": 0, "zero": 0, "one": 0, "multi": 0})
            ar["total"] += 1
            if ns == 0:
                ar["zero"] += 1
            elif ns == 1:
                ar["one"] += 1
            else:
                ar["multi"] += 1

            dkey = (t.difficulty or "medium").strip().lower()
            if dkey not in skill_by_diff:
                dkey = "medium"
            skill_by_diff[dkey]["total"] += 1
            if ns >= 1:
                skill_by_diff[dkey]["any"] += 1
            if ns >= 2:
                skill_by_diff[dkey]["multi"] += 1

        skill_type_rows_list: list[str] = []
        for at, d in sorted(skill_by_type.items(), key=lambda kv: (-kv[1]["total"], kv[0])):
            t_any = d["one"] + d["multi"]
            t_pct = (100.0 * t_any / d["total"]) if d["total"] else 0.0
            t_mul_pct = (100.0 * d["multi"] / d["total"]) if d["total"] else 0.0
            skill_type_rows_list.append(
                f"<tr><td>{_agent_chip(at) if at != '(unassigned)' else _escape(at)}</td>"
                f"<td>{d['total']}</td><td>{d['zero']}</td><td>{d['one']}</td><td>{d['multi']}</td>"
                f"<td>{_adopt_bar(t_pct)}</td><td>{t_mul_pct:.1f}%</td></tr>"
            )

        skill_diff_rows_list: list[str] = []
        for dkey, d in skill_by_diff.items():
            d_pct = (100.0 * d["any"] / d["total"]) if d["total"] else 0.0
            skill_diff_rows_list.append(
                f"<tr><td>{_diff_pill(dkey)}</td><td>{d['total']}</td><td>{d['any']}</td><td>{d['multi']}</td>"
                f"<td>{_adopt_bar(d_pct)}</td></tr>"
            )

        skill_adoption_card = (
            "<div class='sw-card'>"
            + _card_head(
                "On-Demand Skill Adoption (<code>load_skill</code>)",
                "Share of non-removed tasks that loaded >=1 or 2+ distinct on-demand skills via load_skill, broken down by attributed model, difficulty, and required_agent_type.",
            )
            + f"<p class='dim' style='margin-top:0'><b>{n_any_skill} / {n_active_tasks}</b> tasks ({pct_any_all:.1f}%) loaded &ge;1 skill "
            f"&middot; <b>{n_multi_skill}</b> tasks ({pct_multi_all:.1f}%) loaded 2+ distinct skills.</p>"
            "<div class='sw-chart-grid'>"
            "<div class='sw-table-wrap'><h4>By Model</h4><table><thead><tr>"
            "<th>Model</th><th>Tasks</th><th>&ge;1 Skill</th><th>2+ Skills</th><th>Adoption %</th>"
            f"</tr></thead><tbody>{''.join(skill_model_rows_list) or _empty_row(5)}</tbody></table></div>"
            "<div class='sw-table-wrap'><h4>By Difficulty</h4><table><thead><tr>"
            "<th>Difficulty</th><th>Tasks</th><th>&ge;1 Skill</th><th>2+ Skills</th><th>Adoption %</th>"
            f"</tr></thead><tbody>{''.join(skill_diff_rows_list)}</tbody></table></div>"
            "</div>"
            "<div class='sw-table-wrap' style='margin-top:12px'><h4>By Agent Type</h4><table><thead><tr>"
            "<th>Agent Type</th><th>Tasks</th><th>0 Skills</th><th>1 Skill</th><th>2+ Skills</th><th>% Any Skill</th><th>% Multi-Skill</th>"
            f"</tr></thead><tbody>{''.join(skill_type_rows_list) or _empty_row(7)}</tbody></table></div>"
            "</div>"
            if skill_rows_list
            else ""
        )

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

        diff_rows_list: list[str] = []
        for d, v in by_diff.items():
            fp_str = f"{(100.0 * v['first_pass'] / v['verified']):.0f}%" if v["verified"] else "-"
            avg_req = (v["requeues"] / v["total"]) if v["total"] else 0.0
            diff_rows_list.append(
                f"<tr><td>{_diff_pill(d)}</td><td>{v['total']}</td><td>{v['verified']}</td><td>{v['failed']}</td>"
                f"<td>{fp_str}</td><td>{avg_req:.2f}</td><td>{v['escalated']}</td><td>${v['cost']:.4f}</td></tr>"
            )
        diff_rows = "".join(diff_rows_list)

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
        avg_dur_label = _fmt_dur(sum(durations) / len(durations)) if durations else "-"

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
                    f"<td>{_agent_chip(rt.required_agent_type)}</td><td>{_diff_pill(rt.difficulty)}</td>"
                    f"<td>{_fmt_dur(run_s)}</td><td>{_fmt_dur(idle_s)}</td></tr>"
                )
        slow_card = (
            "<div class='sw-card'>"
            + _card_head(
                "Slow / Potentially Stuck Tasks",
                "Currently running tasks whose elapsed duration since updated_at is >= 10 minutes or whose idle time since the latest task_activity event is >= 5 minutes.",
            )
            + "<div class='sw-table-wrap'><table><thead><tr>"
            "<th>Task</th><th>Agent</th><th>Difficulty</th><th>Running</th><th>Since Last Activity</th>"
            f"</tr></thead><tbody>{''.join(slow_rows_list)}</tbody></table></div></div>"
            if slow_rows_list
            else ""
        )

        issues = store.get_recent_issues(limit=20)
        issue_rows = "".join(
            f"<tr><td>{_rel_time(it.get('ts'))}</td>"
            f"<td><a href='/task/{it['task_id']}'>#{it['task_id']} {_escape((it.get('title') or '')[:45])}</a></td>"
            f"<td>{_pill(str(it.get('kind') or ''))}</td>"
            f"<td>{_escape((it.get('note') or '')[:180])}</td></tr>"
            for it in issues
        ) or _empty_row(4)

        state_palette = [
            ("Verified", sum(1 for t in all_tasks if t.state == "verified"), STATE_COLORS["verified"]),
            ("Running", sum(1 for t in all_tasks if t.state == "running"), STATE_COLORS["running"]),
            ("Awaiting verify", sum(1 for t in all_tasks if t.state == "completed"), STATE_COLORS["completed"]),
            ("Queued", sum(1 for t in all_tasks if t.state == "queued"), "#94a3b8"),
            ("Failed", sum(1 for t in all_tasks if t.state == "failed"), STATE_COLORS["failed"]),
            ("Proposed", sum(1 for t in all_tasks if t.state == "proposed"), "#818cf8"),
        ]
        state_slices = [(lbl, float(cnt), col, str(cnt)) for lbl, cnt, col in state_palette if cnt > 0]
        tot_type_cost = sum(d["cost"] for d in by_type.values())
        if tot_type_cost > 0:
            agent_slices = [
                (
                    at,
                    d["cost"],
                    AGENT_TYPE_COLORS.get(at.lower(), _FALLBACK_PALETTE[i % len(_FALLBACK_PALETTE)]),
                    f"${d['cost']:.4f}",
                )
                for i, (at, d) in enumerate(sorted(by_type.items(), key=lambda kv: -kv[1]["cost"]))
                if d["cost"] > 0
            ]
            agent_chart_title = "Cost by Agent Type"
            agent_chart_tip = (
                "Share of total run USD cost by role. Worker roles sum task_usage.cost for tasks of that required_agent_type; "
                "kg sums daemon_usage KG extraction spend; daemon sums remaining daemon_usage (paper & embeddings); "
                "orchestrator is residual non-task/non-daemon spend (total_cost - task_cost - daemon_cost)."
            )
            agent_center = (
                f"${tot_type_cost:.4f}",
                "total cost" if (orch_cost > 1e-6 or daemon_cost > 1e-6) else "attributed",
            )
        else:
            agent_slices = [
                (
                    at,
                    float(d["total"]),
                    AGENT_TYPE_COLORS.get(at.lower(), _FALLBACK_PALETTE[i % len(_FALLBACK_PALETTE)]),
                    f"{d['total']} tasks",
                )
                for i, (at, d) in enumerate(sorted(by_type.items(), key=lambda kv: -kv[1]["total"]))
                if d["total"] > 0
            ]
            agent_chart_title = "Tasks by Agent Type"
            agent_chart_tip = "Distribution of all non-removed and removed tasks grouped by required_agent_type."
            agent_center = (str(total_tasks), "tasks")
        state_chart_tip = "Breakdown of all tasks by lifecycle state (Verified, Running, Awaiting verify, Queued, Failed, Proposed)."
        charts_row = (
            f"<div class='sw-chart-grid'>"
            f"<div class='sw-card sw-chart-card' style='margin:0' data-tooltip='{_escape(state_chart_tip)}' title='{_escape(state_chart_tip)}'>"
            f"{_card_head('Task State Distribution', state_chart_tip, interactive=False)}"
            f"{_svg_donut(state_slices, str(total_tasks), 'total tasks')}</div>"
            f"<div class='sw-card sw-chart-card' style='margin:0' data-tooltip='{_escape(agent_chart_tip)}' title='{_escape(agent_chart_tip)}'>"
            f"{_card_head(agent_chart_title, agent_chart_tip, interactive=False)}"
            f"{_svg_donut(agent_slices, agent_center[0], agent_center[1])}</div>"
            f"</div>"
        )

        tot_active_diff = max(1, sum(v["total"] for v in by_diff.values()))
        e_pct = 100.0 * by_diff["easy"]["total"] / tot_active_diff
        m_pct = 100.0 * by_diff["medium"]["total"] / tot_active_diff
        h_pct = 100.0 * by_diff["hard"]["total"] / tot_active_diff
        diff_bar_tip = (
            "Actual share of non-removed tasks assigned each difficulty tier (tier_count / active_tasks * 100) "
            "compared against the orchestrator's target mix."
        )
        diff_bar_card = (
            f"<div class='sw-card sw-chart-card' data-tooltip='{_escape(diff_bar_tip)}' title='{_escape(diff_bar_tip)}'>"
            f"{_card_head('Difficulty Mix (Actual vs Target)', diff_bar_tip, interactive=False)}"
            f"<div style='font-size:.82rem; color:var(--muted); display:flex; justify-content:space-between'>"
            f"<span>Actual: Easy {e_pct:.0f}% · Medium {m_pct:.0f}% · Hard {h_pct:.0f}%</span>"
            f"<span>Target: Easy 55% · Medium 30% · Hard 15%</span></div>"
            f"<div class='sw-pbar'>"
            f"<div class='sw-pbar-seg seg-easy' style='width:{e_pct:.2f}%'></div>"
            f"<div class='sw-pbar-seg seg-medium' style='width:{m_pct:.2f}%'></div>"
            f"<div class='sw-pbar-seg seg-hard' style='width:{h_pct:.2f}%'></div>"
            f"</div></div>"
        )

        summary_cards = (
            "<div class='sw-kpi-grid'>"
            + _kpi_card(
                "Verification pass rate",
                f"{pass_rate:.1f}%",
                f"<small>{len(verified_tasks)}/{judged} terminal judged</small>",
                "Share of terminal judged tasks that passed verification: verified / (verified + failed) * 100 (excludes running, queued, awaiting verify, and removed tasks).",
                tone="kpi-ok",
                value_cls="ok",
            )
            + _kpi_card(
                "First-pass verified",
                f"{first_pass_rate:.1f}%",
                f"<small>{len(first_pass)}/{len(verified_tasks)} zero-requeue</small>",
                "Share of verified tasks that passed verification on their first attempt without any requeues: (verified with requeue_count = 0) / verified * 100.",
                tone="kpi-ok",
                value_cls="ok",
            )
            + _kpi_card(
                "Throughput &amp; Avg Duration",
                f"{verified_per_hr:.1f}/hr",
                f"<small>avg {avg_dur_label} / task</small>",
                "Verified tasks divided by elapsed run hours since started_at. Avg duration is the mean active runtime across completed/verified tasks.",
            )
            + _kpi_card(
                "Cost / verified task",
                f"${cost_per_verified:.4f}",
                f"<small>avg {avg_requeues:.2f} requeues/task</small>",
                "Direct worker LLM cost spent per verified task: sum(task_usage.cost for verified tasks) / len(verified tasks). Excludes failed/running tasks, orchestrator, and daemon spend.",
                tone="kpi-gold",
            )
            + _kpi_card(
                "Productive vs Failed spend",
                f"${productive_cost:.4f}",
                f"<small class='bad'>${wasted_cost:.4f} on failed tasks</small>",
                "Productive spend is the sum of task_usage.cost on verified tasks; failed spend (subtitle) is the sum of task_usage.cost on failed tasks. Excludes running tasks, orchestrator, and daemon overhead.",
                tone="kpi-bad",
            )
            + "</div>"
        )
        return _base_html("analytics") + (
            "<div class='sw-card'><h1>Run Analytics &amp; Usage</h1><p class='dim'>Token consumption, budget caps, verification efficiency, throughput, retry rates, and cost attribution across models, agent types, difficulties, and tasks. Hover any KPI card or <code>?</code> header for its formula.</p></div>"
            f"{usage_kpi_cards}"
            f"{summary_cards}"
            f"{charts_row}"
            f"{daemon_spend_card}"
            f"{model_chart}"
            f"{model_solved_card}"
            f"{model_first_pass_card}"
            f"{diff_bar_card}"
            f"{slow_card}"
            "<div class='sw-card'>"
            + _card_head(
                "Performance &amp; Cost by Difficulty",
                "Non-removed task outcomes, 1st-Pass Rate (zero-requeue verified / verified), average requeues per task, escalated retries (requeued medium/hard tasks), and summed task_usage.cost grouped by difficulty.",
            )
            + "<div class='sw-table-wrap'><table><thead><tr>"
            "<th>Difficulty</th><th>Total</th><th>Verified</th><th>Failed</th><th>1st-Pass Rate</th><th>Avg Requeues</th><th>Escalated</th><th>Attributed Cost</th>"
            f"</tr></thead><tbody>{diff_rows}</tbody></table></div></div>"
            "<div class='sw-card'>"
            + _card_head(
                "Performance by Agent Type",
                "Task volume, outcomes, 1st-Pass Rate (zero-requeue verified / verified), average requeues, and summed task_usage.cost by required_agent_type, plus separate rows for KG extraction (daemon_usage category='kg'), remaining daemon spend (paper & embeddings), and residual orchestrator spend (total_cost - task_cost - daemon_cost).",
            )
            + "<div class='sw-table-wrap'><table><thead><tr>"
            "<th>Agent Type</th><th>Total</th><th>Verified</th><th>Failed</th><th>1st-Pass Rate</th><th>Avg Requeues</th><th>Attributed Cost</th>"
            f"</tr></thead><tbody>{type_rows}</tbody></table></div></div>"
            f"{skill_card}"
            f"{skill_adoption_card}"
            f"{model_breakdown}"
            f"{by_task_card}"
            "<div class='sw-card'>"
            + _card_head(
                "Recent Retries &amp; Issues",
                "Most recent 20 non-verified task events (requeues, failures, errors, or nudges) ordered newest first.",
            )
            + "<div class='sw-table-wrap'><table><thead><tr>"
            "<th>Time</th><th>Task</th><th>Event</th><th>Detail</th>"
            f"</tr></thead><tbody>{issue_rows}</tbody></table></div></div>"
        ) + _end_html()

    return router
