"""FastAPI dashboard for monitoring and user intervention, served inside the daemon process."""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import html
import json
import math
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
    ("/dag", "DAG", "dag"),
    ("/agents", "Agents", "agents"),
    ("/orchestrator", "Orchestrator", "orchestrator"),
    ("/memory", "Memory", "memory"),
    ("/run", "Run", "run"),
    ("/report", "Report", "report"),
    ("/paper", "Paper", "paper"),
    ("/usage", "Usage", "usage"),
    ("/analytics", "Analytics", "analytics"),
]


def _render_md(text: str) -> str:
    """Lightweight, XSS-safe Markdown-to-HTML renderer for /report and /paper editorial views."""
    import re

    src = text or ""
    if not src.strip():
        return ""
    lines = src.splitlines()
    out: list[str] = []
    in_code = False
    code_buf: list[str] = []
    in_list = False

    def _inline(s: str) -> str:
        s = html.escape(s)
        s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
        s = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", s)
        return s

    for raw in lines:
        if raw.strip().startswith("```"):
            if in_list:
                out.append("</ul>")
                in_list = False
            if in_code:
                out.append("<pre class='result'>" + html.escape("\n".join(code_buf)) + "</pre>")
                code_buf = []
                in_code = False
            else:
                in_code = True
            continue
        if in_code:
            code_buf.append(raw)
            continue
        s = raw.strip()
        if not s:
            if in_list:
                out.append("</ul>")
                in_list = False
            continue
        m_h = re.match(r"^(#{1,4})\s+(.*)$", s)
        if m_h:
            if in_list:
                out.append("</ul>")
                in_list = False
            lvl = min(4, len(m_h.group(1)))
            out.append(f"<h{lvl}>{_inline(m_h.group(2))}</h{lvl}>")
            continue
        if s.startswith(("- ", "* ")):
            if not in_list:
                out.append("<ul>")
                in_list = True
            out.append(f"<li>{_inline(s[2:])}</li>")
            continue
        if in_list:
            out.append("</ul>")
            in_list = False
        out.append(f"<p>{_inline(s)}</p>")
    if in_code and code_buf:
        out.append("<pre class='result'>" + html.escape("\n".join(code_buf)) + "</pre>")
    if in_list:
        out.append("</ul>")
    return "\n".join(out)


def _fmt_bytes(size: int | float | None) -> str:
    """Format a byte count into a human-readable string (e.g. 512 B, 12.4 KB, 1.8 MB)."""
    n = max(0.0, float(size or 0))
    if n < 1024:
        return f"{int(n)} B"
    for unit in ("KB", "MB", "GB", "TB"):
        n /= 1024.0
        if n < 1024.0 or unit == "TB":
            return f"{n:.1f} {unit}"
    return f"{n:.1f} TB"


def _rel_time(ts: str | None) -> str:
    """Render an ISO timestamp as a concise relative time with the full ISO string on hover."""
    raw = (ts or "").strip()
    if not raw:
        return "<span class='dim'>-</span>"
    try:
        dt = datetime.fromisoformat(raw)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        secs = int((datetime.now(timezone.utc) - dt).total_seconds())
        if secs < 0:
            label = "just now"
        elif secs < 60:
            label = f"{secs}s ago"
        elif secs < 3600:
            label = f"{secs // 60}m ago"
        elif secs < 86400:
            label = f"{secs // 3600}h {(secs % 3600) // 60}m ago"
        else:
            label = f"{secs // 86400}d {(secs % 86400) // 3600}h ago"
        return f"<span title='{html.escape(raw)}'>{label}</span>"
    except (TypeError, ValueError):
        return f"<span>{html.escape(raw[:19])}</span>"


def _svg_donut(
    slices: list[tuple[str, float, str, str]],
    center_label: str = "",
    center_sub: str = "",
    size: int = 152,
) -> str:
    """Render a zero-dependency inline SVG donut chart with an adjacent legend.

    Each slice is `(label, value, color, value_text)`.
    """
    nonzero = [(lbl, float(val), col, vtxt) for lbl, val, col, vtxt in slices if float(val) > 0]
    total = sum(v for _, v, _, _ in nonzero)
    r = 52.0
    cx = cy = size / 2.0
    circ = 2.0 * math.pi * r
    stroke_w = 18.0

    rings: list[str] = [
        f"<circle cx='{cx:.1f}' cy='{cy:.1f}' r='{r:.1f}' fill='none' stroke='var(--surface-2)' stroke-width='{stroke_w:.1f}'/>"
    ]
    if total > 0:
        offset = 0.0
        for lbl, val, col, vtxt in nonzero:
            frac = val / total
            dash = max(0.0, frac * circ)
            gap = max(0.0, circ - dash)
            rings.append(
                f"<circle cx='{cx:.1f}' cy='{cy:.1f}' r='{r:.1f}' fill='none' "
                f"stroke='{col}' stroke-width='{stroke_w:.1f}' "
                f"stroke-dasharray='{dash:.2f} {gap:.2f}' stroke-dashoffset='{-offset:.2f}' "
                f"transform='rotate(-90 {cx:.1f} {cy:.1f})'>"
                f"<title>{html.escape(lbl)}: {html.escape(vtxt)} ({100.0 * frac:.1f}%)</title></circle>"
            )
            offset += dash

    center_html = (
        f"<text x='{cx:.1f}' y='{cy - 2:.1f}' text-anchor='middle' fill='var(--ink)' "
        f"font-size='15' font-weight='700'>{html.escape(center_label)}</text>"
        f"<text x='{cx:.1f}' y='{cy + 15:.1f}' text-anchor='middle' fill='var(--muted)' "
        f"font-size='10.5'>{html.escape(center_sub)}</text>"
    )
    svg = (
        f"<svg class='sw-donut' width='{size}' height='{size}' viewBox='0 0 {size} {size}' "
        f"role='img' aria-label='{html.escape(center_label or 'Chart')}'>"
        f"{''.join(rings)}{center_html}</svg>"
    )
    if nonzero:
        leg_items = "".join(
            f"<div class='sw-legend-row'>"
            f"<span class='sw-legend-dot' style='background:{col}'></span>"
            f"<span class='sw-legend-lbl' title='{html.escape(lbl)}'>{html.escape(lbl)}</span>"
            f"<span class='sw-legend-val'>{html.escape(vtxt)} "
            f"<small class='dim'>({100.0 * val / total:.0f}%)</small></span></div>"
            for lbl, val, col, vtxt in nonzero
        )
    else:
        leg_items = "<div class='dim' style='font-style:italic'>No data yet</div>"
    return f"<div class='sw-donut-wrap'>{svg}<div class='sw-legend'>{leg_items}</div></div>"


def _highlight_terms(text: str, query: str) -> str:
    """HTML-escape text and highlight query keywords (3+ chars) with <mark class='sw-hl'>."""
    import re

    escaped = html.escape(text or "")
    terms = sorted(
        {tok for tok in re.findall(r"[A-Za-z0-9_]{3,}", query or "")},
        key=len,
        reverse=True,
    )[:12]
    if not terms:
        return escaped
    pat = re.compile("(" + "|".join(re.escape(t) for t in terms) + ")", re.IGNORECASE)
    return pat.sub(r"<mark class='sw-hl'>\1</mark>", escaped)


def _base_html(current: str = "queue") -> str:
    nav_items = "".join(
        f"<a class='sw-nav' href='{href}' data-active='{'on' if key == current else ''}'>{label}</a>"
        for href, label, key in NAV
    )
    return f"""
    <!doctype html><html lang="en" data-theme="dark"><head><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>Erebor Dashboard</title>
    <link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E%3Crect width='32' height='32' rx='7' fill='%23121b28' stroke='%23d4a035' stroke-width='1.5'/%3E%3Cpolygon points='4,25 11,13 16,6 21,13 28,25' fill='%232e3d54' stroke='%23d4a035' stroke-width='1.2'/%3E%3Cpolygon points='12,25 12,19 14.5,16.5 17.5,16.5 20,19 20,25' fill='%230c121b' stroke='%23d4a035' stroke-width='1'/%3E%3Cpolygon points='16,18 18.2,21.2 16,24.2 13.8,21.2' fill='%238bd8ff'/%3E%3C/svg%3E">
    <script>
      (function(){{
        try {{
          if (localStorage.getItem('erebor_theme') === 'light') {{
            document.documentElement.removeAttribute('data-theme');
          }}
        }} catch(e){{}}
      }})();
    </script>
    <style>
      :root{{
        --bg:#f1f4f9; --surface:#ffffff; --surface-2:#f8fafc; --ink:#0f172a; --muted:#64748b;
        --border:#e2e8f0; --accent:#0284c7; --accent-hover:#0369a1; --gold:#d4a035;
        --ok:#15803d; --ok-bg:#dcfce7; --bad:#b91c1c; --bad-bg:#fee2e2;
        --warn:#a16207; --warn-bg:#fef3c7; --radius:12px;
        --shadow:0 1px 2px rgba(15,23,42,.05), 0 4px 12px rgba(15,23,42,.03);
        --header-bg:rgba(255,255,255,.86); --row-hover:#f8fbff; --th-bg:#f8fafc;
        --code-bg:#f1f5f9;
      }}
      html[data-theme="dark"]{{
        --bg:#0b111b; --surface:#111a28; --surface-2:#162234; --ink:#e2e8f0; --muted:#94a3b8;
        --border:#223047; --accent:#38bdf8; --accent-hover:#7dd3fc; --gold:#e6b74c;
        --ok:#4ade80; --ok-bg:rgba(34,197,94,.16); --bad:#f87171; --bad-bg:rgba(239,68,68,.18);
        --warn:#fbbf24; --warn-bg:rgba(245,158,11,.16);
        --shadow:0 1px 2px rgba(0,0,0,.35), 0 8px 24px rgba(0,0,0,.22);
        --header-bg:rgba(17,26,40,.85); --row-hover:rgba(56,189,248,.06); --th-bg:#142032;
        --code-bg:#0d1522;
      }}
      *{{box-sizing:border-box}}
      html,body{{margin:0;padding:0}}
      body{{
        font-family:Inter,system-ui,-apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif;
        background:var(--bg); color:var(--ink); line-height:1.55; font-size:14.5px;
        -webkit-font-smoothing:antialiased; font-variant-numeric:tabular-nums;
      }}
      a{{color:var(--accent); text-decoration:none}}
      a:hover{{text-decoration:underline}}
      .sw-header{{
        background:var(--header-bg); backdrop-filter:blur(12px); -webkit-backdrop-filter:blur(12px);
        border-bottom:1px solid var(--border);
        padding:.75rem 1.5rem; position:sticky; top:0; z-index:20;
      }}
      .sw-header-inner{{max-width:1600px; margin:0 auto; display:flex; align-items:center; gap:1rem; flex-wrap:wrap}}
      .sw-brand{{font-weight:700; font-size:1.05rem; color:var(--ink); display:flex; align-items:center; gap:.55rem; margin-right:.5rem}}
      .sw-brand svg{{flex:none}}
      .sw-nav-wrap{{display:flex; gap:.25rem; flex-wrap:wrap; align-items:center}}
      .sw-nav{{padding:.38rem .85rem; border-radius:999px; color:var(--muted); font-size:.88rem; font-weight:500; transition:all .15s ease}}
      .sw-nav:hover{{text-decoration:none; color:var(--ink); background:var(--surface-2)}}
      .sw-nav[data-active="on"]{{background:var(--accent); color:#0b111b; font-weight:600}}
      html:not([data-theme="dark"]) .sw-nav[data-active="on"]{{color:#fff}}
      .sw-header-controls{{margin-left:auto; display:flex; align-items:center; gap:.5rem}}
      .sw-main{{max-width:1600px; width:100%; margin:0 auto; padding:1.35rem 1.5rem 2.5rem}}
      .sw-card{{
        background:var(--surface); border:1px solid var(--border); border-radius:var(--radius);
        padding:1.15rem 1.35rem; margin-bottom:1.15rem; box-shadow:var(--shadow);
      }}
      .sw-kpi{{border-top:3px solid var(--accent)}}
      .sw-kpi.kpi-ok{{border-top-color:var(--ok)}}
      .sw-kpi.kpi-gold{{border-top-color:var(--gold)}}
      .sw-kpi.kpi-bad{{border-top-color:var(--bad)}}
      .sw-banner{{
        background:linear-gradient(135deg, var(--surface) 0%, var(--surface-2) 100%);
        border:1px solid var(--border); border-left:4px solid var(--gold);
        border-radius:var(--radius); padding:1rem 1.35rem; margin-bottom:1.15rem; box-shadow:var(--shadow);
      }}
      .sw-pulse{{display:inline-block; width:8px; height:8px; border-radius:50%; background:var(--ok); margin-right:.4rem; box-shadow:0 0 0 0 rgba(34,197,94,.6); animation:swpulse 2s infinite}}
      @keyframes swpulse{{0%{{box-shadow:0 0 0 0 rgba(34,197,94,.55)}} 70%{{box-shadow:0 0 0 7px rgba(34,197,94,0)}} 100%{{box-shadow:0 0 0 0 rgba(34,197,94,0)}}}}
      .sw-pbar{{display:flex; height:10px; border-radius:999px; overflow:hidden; background:var(--surface-2); border:1px solid var(--border); margin:.6rem 0 .35rem}}
      .sw-pbar-seg{{height:100%; transition:width .3s ease}}
      .seg-verified{{background:#16a34a}} .seg-running{{background:#0ea5e9}} .seg-completed{{background:#eab308}}
      .seg-queued{{background:#94a3b8}} .seg-failed{{background:#dc2626}}
      .seg-easy{{background:#16a34a}} .seg-medium{{background:#d97706}} .seg-hard{{background:#dc2626}}
      .sw-hbar-wrap{{display:flex; align-items:center; gap:.5rem}}
      .sw-hbar{{flex:1; max-width:110px; height:7px; border-radius:999px; background:var(--surface-2); border:1px solid var(--border); overflow:hidden}}
      .sw-hbar-fill{{height:100%; border-radius:999px; background:var(--accent)}}
      .sw-hbar-fill.ok{{background:var(--ok)}} .sw-hbar-fill.gold{{background:var(--gold)}}
      h1{{font-size:1.4rem; margin:0 0 .3rem; letter-spacing:-.01em}}
      h2{{font-size:1.18rem; margin:0 0 .7rem}}
      h3{{font-size:.98rem; margin:1rem 0 .5rem; letter-spacing:.01em}}
      p{{margin:.35rem 0}}
      small{{color:var(--muted)}}
      table{{border-collapse:collapse; width:100%; font-size:.88rem}}
      th,td{{padding:.55rem .7rem; text-align:left; vertical-align:top; border-bottom:1px solid var(--border)}}
      th{{font-weight:600; color:var(--muted); font-size:.74rem; text-transform:uppercase; letter-spacing:.05em; background:var(--th-bg); position:sticky; top:0; z-index:2}}
      tr:last-child td{{border-bottom:none}}
      tbody tr:hover td{{background:var(--row-hover)}}
      .sw-desc-clamp{{display:-webkit-box; -webkit-line-clamp:2; -webkit-box-orient:vertical; overflow:hidden; max-width:440px; color:var(--muted); font-size:.85rem}}
      .sw-empty{{text-align:center; color:var(--muted); padding:2rem 0; font-style:italic}}
      .pill{{display:inline-block; padding:.14rem .55rem; border-radius:999px; font-size:.76rem; font-weight:600; white-space:nowrap}}
      .ok{{color:var(--ok)}} .bad{{color:var(--bad)}} .dim{{color:var(--muted); font-weight:400}}
      .pill.ok{{background:var(--ok-bg); color:var(--ok)}} .pill.bad{{background:var(--bad-bg); color:var(--bad)}}
      .pill.state-verified,.pill.state-answered,.pill.state-active{{background:var(--ok-bg); color:var(--ok)}}
      .pill.state-running,.pill.state-working{{background:rgba(14,165,233,.16); color:#0284c7}}
      html[data-theme="dark"] .pill.state-running,html[data-theme="dark"] .pill.state-working{{background:rgba(56,189,248,.18); color:#38bdf8}}
      .pill.state-completed,.pill.state-paused{{background:var(--warn-bg); color:var(--warn)}}
      .pill.state-queued,.pill.state-idle{{background:rgba(148,163,184,.16); color:#475569}}
      html[data-theme="dark"] .pill.state-queued,html[data-theme="dark"] .pill.state-idle{{background:rgba(148,163,184,.18); color:#cbd5e1}}
      .pill.state-proposed{{background:rgba(99,102,241,.14); color:#4f46e5}}
      html[data-theme="dark"] .pill.state-proposed{{background:rgba(129,140,248,.18); color:#a5b4fc}}
      .pill.state-incomplete{{background:rgba(249,115,22,.16); color:#c2410c}}
      html[data-theme="dark"] .pill.state-incomplete{{background:rgba(251,146,60,.18); color:#fb923c}}
      .pill.state-failed,.pill.state-blocked,.pill.state-stuck,.pill.state-budget_exhausted{{background:var(--bad-bg); color:var(--bad)}}
      .pill.state-removed,.pill.state-ended{{background:var(--surface-2); color:var(--muted); border:1px solid var(--border)}}
      .pill.diff-easy{{background:var(--ok-bg); color:var(--ok)}}
      .pill.diff-medium{{background:var(--warn-bg); color:var(--warn)}}
      .pill.diff-hard{{background:var(--bad-bg); color:var(--bad)}}
      .chip{{display:inline-block; padding:.12rem .5rem; border-radius:6px; font-size:.76rem; font-weight:600; background:var(--surface-2); border:1px solid var(--border); color:var(--ink)}}
      .chip-research{{border-color:#38bdf8; color:#0284c7}} .chip-planner{{border-color:#a855f7; color:#7e22ce}}
      .chip-code{{border-color:#10b981; color:#047857}} .chip-reviewer{{border-color:#f59e0b; color:#b45309}}
      .chip-extraction{{border-color:#06b6d4; color:#0e7490}} .chip-editor{{border-color:#ec4899; color:#be185d}}
      .chip-synthesis{{border-color:#6366f1; color:#4338ca}}
      html[data-theme="dark"] .chip-research{{color:#38bdf8}} html[data-theme="dark"] .chip-planner{{color:#c084fc}}
      html[data-theme="dark"] .chip-code{{color:#34d399}} html[data-theme="dark"] .chip-reviewer{{color:#fbbf24}}
      html[data-theme="dark"] .chip-extraction{{color:#22d3ee}} html[data-theme="dark"] .chip-editor{{color:#f472b6}}
      html[data-theme="dark"] .chip-synthesis{{color:#818cf8}}
      .sw-stat-value.warn{{color:var(--warn)}}
      .sw-stat-pct{{font-size:.76rem; font-weight:500; color:var(--muted); margin-left:.2rem}}
      .sw-form{{display:inline}}
      input,select,textarea,.sw-btn{{
        font:inherit; font-size:.84rem; padding:.34rem .6rem; border:1px solid var(--border);
        border-radius:8px; background:var(--surface); color:var(--ink); text-decoration:none; display:inline-block;
      }}
      textarea{{width:100%; min-height:84px; resize:vertical; line-height:1.45}}
      .sw-btn{{cursor:pointer; font-weight:500; transition:all .15s ease}}
      .sw-btn:hover{{border-color:var(--accent); color:var(--accent); text-decoration:none}}
      .sw-btn-primary{{background:var(--accent); border-color:var(--accent); color:#fff}}
      html[data-theme="dark"] .sw-btn-primary{{color:#0b111b; font-weight:600}}
      .sw-btn-primary:hover{{opacity:.92; color:#fff}}
      html[data-theme="dark"] .sw-btn-primary:hover{{color:#0b111b}}
      .sw-btn-danger{{color:var(--bad); border-color:rgba(239,68,68,.35)}}
      .sw-btn-danger:hover{{background:var(--bad-bg); border-color:var(--bad); color:var(--bad)}}
      .sw-btn-ok{{color:var(--ok); border-color:rgba(34,197,94,.4)}}
      .sw-btn-ok:hover{{background:var(--ok-bg); border-color:var(--ok); color:var(--ok)}}
      .sw-btn-warn{{color:var(--warn); border-color:rgba(234,179,8,.45)}}
      .sw-btn-warn:hover{{background:var(--warn-bg); border-color:var(--warn); color:var(--warn)}}
      .sw-btn:disabled{{opacity:.42; cursor:not-allowed; pointer-events:none}}
      .sw-kpi-grid{{display:grid; grid-template-columns:repeat(auto-fit, minmax(180px, 1fr)); gap:.85rem; margin-bottom:1.15rem}}
      .sw-chart-grid{{display:grid; grid-template-columns:repeat(auto-fit, minmax(320px, 1fr)); gap:1.15rem; margin-bottom:1.15rem}}
      .sw-donut-wrap{{display:flex; align-items:center; gap:1.25rem; flex-wrap:wrap}}
      .sw-donut{{flex:none}}
      .sw-legend{{flex:1; min-width:160px; display:flex; flex-direction:column; gap:.38rem; font-size:.83rem}}
      .sw-legend-row{{display:flex; align-items:center; gap:.5rem}}
      .sw-legend-dot{{width:10px; height:10px; border-radius:3px; flex:none}}
      .sw-legend-lbl{{flex:1; min-width:0; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; color:var(--ink)}}
      .sw-legend-val{{font-weight:600; white-space:nowrap}}
      .sw-gauge{{height:6px; border-radius:999px; background:var(--surface-2); border:1px solid var(--border); overflow:hidden; margin-top:.45rem}}
      .sw-gauge-fill{{height:100%; border-radius:999px; background:var(--accent); transition:width .3s ease}}
      .sw-gauge-fill.warn{{background:var(--warn)}} .sw-gauge-fill.bad{{background:var(--bad)}}
      mark.sw-hl{{background:rgba(230,183,76,.32); color:inherit; padding:0 .18rem; border-radius:4px}}
      html[data-theme="dark"] mark.sw-hl{{background:rgba(230,183,76,.28); color:#fef08a}}
      .sw-agent-grid{{display:grid; grid-template-columns:repeat(auto-fill, minmax(460px, 1fr)); gap:1rem; margin-bottom:1.15rem}}
      .sw-agent-card{{margin:0; display:flex; flex-direction:column; gap:.7rem; border-left:4px solid var(--border)}}
      .sw-agent-card.is-working{{border-left-color:var(--accent)}}
      .sw-agent-card.is-orch{{border-left-color:var(--gold)}}
      .sw-agent-head{{display:flex; justify-content:space-between; align-items:flex-start; gap:.5rem; flex-wrap:wrap}}
      .sw-agent-task{{background:var(--surface-2); border:1px solid var(--border); border-radius:9px; padding:.65rem .8rem}}
      .sw-agent-feed{{max-height:175px; overflow-y:auto; padding:.45rem .65rem; border:1px solid var(--border); border-radius:8px; background:var(--code-bg); font-size:.82rem}}
      .sw-agent-feed .line{{padding:.28rem 0}}
      .sw-agent-foot{{display:flex; justify-content:space-between; align-items:center; gap:.5rem; flex-wrap:wrap; font-size:.78rem; color:var(--muted); border-top:1px solid var(--border); padding-top:.5rem; margin-top:auto}}
      .sw-kg-stage{{display:grid; grid-template-columns:1fr 340px; gap:1rem; align-items:stretch}}
      .sw-kg-canvas-wrap{{position:relative; border:1px solid var(--border); border-radius:10px; background:var(--code-bg); overflow:hidden; min-height:520px}}
      .sw-kg-canvas-wrap canvas{{display:block; width:100%; height:520px; cursor:grab}}
      .sw-kg-canvas-wrap canvas.dragging{{cursor:grabbing}}
      .sw-kg-toolbar{{display:flex; justify-content:space-between; align-items:center; gap:.5rem; flex-wrap:wrap; margin-bottom:.65rem}}
      .sw-kg-pill{{display:inline-flex; align-items:center; gap:.35rem; padding:.22rem .6rem; border-radius:999px; font-size:.76rem; font-weight:600; border:1px solid var(--border); background:var(--surface-2); color:var(--ink); cursor:pointer; user-select:none; transition:opacity .15s ease}}
      .sw-kg-pill.off{{opacity:.35; text-decoration:line-through}}
      .sw-kg-dot{{width:9px; height:9px; border-radius:50%; display:inline-block}}
      .sw-kg-inspector{{border:1px solid var(--border); border-radius:10px; background:var(--surface-2); padding:.9rem 1rem; overflow-y:auto; max-height:520px; display:flex; flex-direction:column; gap:.55rem}}
      @media (max-width: 980px){{ .sw-kg-stage{{grid-template-columns:1fr}} .sw-kg-inspector{{max-height:360px}} }}
      @media (max-width: 560px){{ .sw-agent-grid{{grid-template-columns:1fr}} }}
      .sw-table-wrap{{overflow-x:auto; border:1px solid var(--border); border-radius:var(--radius); background:var(--surface)}}
      .sw-layout{{display:flex; gap:1.35rem; align-items:flex-start}}
      .sw-sidebar{{flex:0 0 220px; position:sticky; top:72px}}
      .sw-sidebar-right{{flex:0 0 205px; position:sticky; top:72px}}
      .sw-ctrl-card{{
        background:var(--surface); border:1px solid var(--border); border-radius:var(--radius);
        padding:1rem; box-shadow:var(--shadow);
      }}
      .sw-ctrl-stack{{display:flex; flex-direction:column; gap:.55rem; margin-top:.75rem}}
      .sw-ctrl-stack form{{margin:0}}
      .sw-ctrl-btn{{width:100%; text-align:center; padding:.48rem .75rem; font-weight:600}}
      .sw-ctrl-hint{{font-size:.76rem; color:var(--muted); margin-top:.75rem; line-height:1.45}}
      .sw-content{{flex:1; min-width:0}}
      .sw-stat{{
        background:var(--surface); border:1px solid var(--border); border-radius:10px;
        padding:.65rem .95rem; margin-bottom:.5rem; display:flex; align-items:baseline; justify-content:space-between; gap:.5rem;
        text-decoration:none; color:var(--ink); cursor:pointer; position:relative; transition:all .15s ease; box-shadow:var(--shadow);
      }}
      .sw-stat:hover{{border-color:var(--accent); text-decoration:none; transform:translateX(2px)}}
      .sw-stat.active{{border-color:var(--accent); box-shadow:0 0 0 1px var(--accent)}}
      .sw-stat[data-tooltip]::after{{
        content:attr(data-tooltip);
        position:absolute; left:calc(100% + 10px); top:50%; transform:translateY(-50%);
        width:250px; padding:.55rem .75rem; border-radius:8px;
        background:#0f172a; color:#f8fafc; font-size:.76rem; font-weight:400; line-height:1.4;
        box-shadow:0 6px 20px rgba(0,0,0,.28); border:1px solid #334155;
        opacity:0; visibility:hidden; pointer-events:none;
        transition:opacity .15s ease, visibility .15s ease; z-index:30;
      }}
      .sw-stat[data-tooltip]:hover::after{{opacity:1; visibility:visible}}
      .sw-stat-label{{color:var(--muted); font-size:.8rem; font-weight:500}}
      .sw-stat-value{{font-size:1.25rem; font-weight:700}}
      .sw-stat-value.ok{{color:var(--ok)}} .sw-stat-value.bad{{color:var(--bad)}}
      .sw-fields{{display:flex; gap:.5rem; align-items:center; flex-wrap:wrap}}
      .sw-drawer summary{{cursor:pointer; font-weight:600; color:var(--accent); list-style:none; user-select:none}}
      .sw-drawer summary::-webkit-details-marker{{display:none}}
      .sw-drawer[open] summary{{margin-bottom:.75rem}}
      .result{{
        background:var(--code-bg); border:1px solid var(--border); border-radius:8px;
        padding:1rem; white-space:pre-wrap; word-break:break-word; font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace; font-size:.84rem;
      }}
      .sw-prose{{max-width:860px; margin:0 auto; line-height:1.72; font-size:15.5px}}
      .sw-prose h1{{font-size:1.65rem; border-bottom:1px solid var(--border); padding-bottom:.4rem; margin:1.2rem 0 .8rem}}
      .sw-prose h2{{font-size:1.3rem; margin:1.4rem 0 .6rem}}
      .sw-prose h3{{font-size:1.08rem; margin:1.1rem 0 .45rem}}
      .sw-prose code{{background:var(--code-bg); padding:.1rem .35rem; border-radius:4px; font-size:.86em}}
      .sw-prose ul{{padding-left:1.4rem}} .sw-prose li{{margin:.25rem 0}}
      .view{{max-height:440px; overflow-y:auto; padding:.75rem; border:1px solid var(--border); border-radius:8px; background:var(--surface-2)}}
      .line{{padding:.4rem 0; border-bottom:1px dotted var(--border)}}
      .line:last-child{{border-bottom:none}}
      .line code{{color:var(--muted); margin-right:.5rem; font-size:.78rem}}
      button{{font:inherit}}
      @media (max-width: 1100px){{ .sw-layout{{flex-direction:column}} .sw-sidebar,.sw-sidebar-right{{width:100%; position:static}} }}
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
        <span style="letter-spacing:.08em; font-family:Georgia,'Times New Roman',serif; font-size:1.12rem">EREBOR</span>
      </a>
      <nav class="sw-nav-wrap">{nav_items}</nav>
      <div class="sw-header-controls">
        <select id="sw-refresh" title="Auto-refresh interval" style="font-size:.78rem; padding:.25rem .45rem">
          <option value="0">Auto: Off</option>
          <option value="5" selected>Auto: 5s</option>
          <option value="15">Auto: 15s</option>
          <option value="30">Auto: 30s</option>
        </select>
        <button id="sw-theme-btn" class="sw-btn" type="button" title="Toggle dark/light theme" style="font-size:.82rem; padding:.25rem .55rem">Theme</button>
      </div>
    </div></header>
    <main class="sw-main">
    """


def _end_html(auto_refresh: bool = True) -> str:
    refresh_js = (
        """
        if (sel) {
          var raw = localStorage.getItem('erebor_refresh');
          var saved = raw === null ? 5 : (parseInt(raw, 10) || 0);
          sel.value = String(saved);
          applyRefresh(saved);
          sel.addEventListener('change', function(){
            var v = parseInt(sel.value, 10) || 0;
            localStorage.setItem('erebor_refresh', String(v));
            applyRefresh(v);
          });
        }
        """
        if auto_refresh
        else """
        if (sel) { sel.value = '0'; sel.disabled = true; sel.title = 'Auto-refresh paused on this page'; }
        """
    )
    return (
        """</main>
    <script>
      (function(){
        var btn = document.getElementById('sw-theme-btn');
        function syncBtn(){
          var dark = document.documentElement.getAttribute('data-theme') === 'dark';
          if (btn) btn.textContent = dark ? 'Light' : 'Dark';
        }
        syncBtn();
        if (btn) btn.addEventListener('click', function(){
          var dark = document.documentElement.getAttribute('data-theme') === 'dark';
          if (dark) { document.documentElement.removeAttribute('data-theme'); localStorage.setItem('erebor_theme','light'); }
          else { document.documentElement.setAttribute('data-theme','dark'); localStorage.setItem('erebor_theme','dark'); }
          syncBtn();
        });
        var sel = document.getElementById('sw-refresh');
        var timer = null;
        function applyRefresh(sec){
          if (timer) { clearInterval(timer); timer = null; }
          if (sec > 0) {
            timer = setInterval(function(){
              var busy = document.querySelector('details.sw-drawer[open], form input:focus, form textarea:focus, form select:focus');
              if (document.visibilityState === 'visible' && !busy) window.location.reload();
            }, sec * 1000);
          }
        }
        """
        + refresh_js
        + """
      })();
    </script>
    </body></html>"""
    )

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
        for p in (Path("report.md"), Path(artefacts_path) / "report.md"):
            if p.is_file():
                return True
        return bool(store.get_tasks(["verified"]))

    def _activity_line(r: dict) -> str:
        detail = _escape(r.get("detail") or "")[:200]
        extra = f" <span class='dim'>{detail}</span>" if detail else ""
        st = str(r.get("stage") or "")
        scls = (
            "bad" if st in ("error", "retry", "stopped")
            else "diff-medium" if st in ("nudge", "verify_start")
            else "ok" if st in ("verify", "verify_done", "result", "claim")
            else ""
        )
        return (
            f"<div class='line'><code>{_escape(r['ts'])[11:19]}</code> "
            f"<span class='pill {scls}'>{_escape(st)}</span> {_escape(r['message'])}{extra}</div>"
        )

    _SEMANTIC_STATES = {
        "verified", "running", "completed", "queued", "proposed",
        "failed", "removed", "blocked", "working", "idle", "active", "stuck",
        "answered", "ended", "budget_exhausted",
    }

    def _pill(state: str) -> str:
        st = (state or "").strip().lower()
        if st in _SEMANTIC_STATES:
            cls = f"state-{st}"
        elif st in ("requeued", "nudge"):
            cls = "state-completed"
        else:
            cls = ""
        return f"<span class='pill {cls}'>{_escape(state)}</span>"

    def _diff_pill(difficulty: str) -> str:
        d = (difficulty or "medium").strip().lower()
        cls = f"diff-{d}" if d in ("easy", "medium", "hard") else "diff-medium"
        return f"<span class='pill {cls}'>{_escape(d)}</span>"

    _AGENT_CHIP_TYPES = {"research", "planner", "code", "reviewer", "extraction", "editor", "synthesis"}

    def _agent_chip(agent_type: str | None) -> str:
        at = (agent_type or "").strip()
        if not at:
            return "<span class='dim'>-</span>"
        cls = f"chip-{at.lower()}" if at.lower() in _AGENT_CHIP_TYPES else ""
        return f"<span class='chip {cls}'>{_escape(at)}</span>"

    _DIFF_ORDER = {"easy": 0, "medium": 1, "hard": 2}

    @app.get("/", response_class=HTMLResponse)
    def index(
        request: Request,
        state: str = "",
        difficulty: str = "",
        agent_type: str = "",
        q: str = "",
        ready_only: bool = False,
        blocked_only: bool = False,
        sort: str = "",
        order: str = "asc",
    ) -> str:
        from urllib.parse import urlencode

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
            f"<tr><td>{t.id}</td><td><a href='/task/{t.id}' style='font-weight:600'>{_escape(t.title)}</a>"
            f"{' <span class=&quot;pill bad&quot;>(awaiting verification)</span>' if t.id in stale_completed else ''}</td>"
            f"<td><div class='sw-desc-clamp' title='{_escape(t.description)}'>{_escape(t.description)}</div></td>"
            f"<td>{_agent_chip(t.required_agent_type)}</td>"
            f"<td>{_diff_pill(t.difficulty)}</td>"
            f"<td>{_state_cell(t)}</td>"
            f"<td>{_blocked_by(t)}</td>"
            f"<td>{t.requeue_count}</td>"
            f"<td><form class='sw-form' method='post' action='/end' "
            f"onsubmit=\"return confirm('Remove task #{t.id}? This marks it as removed.')\">"
            f"<input type='hidden' name='id' value='{t.id}'>"
            f"<button class='sw-btn sw-btn-danger'>End</button></form></td></tr>"
            for t in tasks
        ) or _empty_row(9)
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
            return ("?" + urlencode(qs)) if qs else ""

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
            f"</div>"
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
            f"<th>Agent</th><th>Difficulty</th><th>State</th><th>Blocked by</th><th>Requeues</th><th>End</th></tr></thead>"
            f"<tbody>{rows}</tbody></table></div>"
            f"</div>"
            f"{controls_panel}"
            f"</div>"
        ) + _end_html()

    @app.get("/dag/api")
    def dag_api() -> Response:
        return Response(
            json.dumps(store.get_dag_data()),
            media_type="application/json",
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/dag", response_class=HTMLResponse)
    def dag_page(request: Request) -> str:
        dag = store.get_dag_data()
        n_nodes = len(dag["nodes"])
        n_edges = len(dag["edges"])
        max_d = max((n["depth"] for n in dag["nodes"]), default=0)
        state_colors_js = json.dumps(
            {
                "verified": "#4ade80",
                "running": "#38bdf8",
                "completed": "#fbbf24",
                "queued": "#94a3b8",
                "proposed": "#a5b4fc",
                "failed": "#f87171",
                "removed": "#475569",
            }
        )
        legend = "".join(
            f"<span class='sw-kg-pill' style='cursor:default'><span class='sw-kg-dot' style='background:{col}'></span>{st}</span>"
            for st, col in (
                ("verified", "#4ade80"),
                ("running", "#38bdf8"),
                ("completed", "#fbbf24"),
                ("queued", "#94a3b8"),
                ("proposed", "#a5b4fc"),
                ("failed", "#f87171"),
            )
        )
        dag_script = f"""
        <script>
        (function(){{
          var canvas = document.getElementById('dag-canvas');
          if (!canvas) return;
          var ctx = canvas.getContext('2d');
          var inspector = document.getElementById('dag-inspector');
          var COLORS = {state_colors_js};
          var nodes = [], edges = [], byId = {{}};
          var cam = {{x: 0, y: 0, s: 1}};
          var hovered = null, selected = null, panning = false;
          var dragStart = {{x: 0, y: 0, cx: 0, cy: 0}};

          function esc(s) {{
            return String(s||'').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');
          }}
          function resize() {{
            var dpr = window.devicePixelRatio || 1;
            var w = canvas.clientWidth || 760, h = canvas.clientHeight || 540;
            canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
            ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
          }}
          resize();
          window.addEventListener('resize', resize);

          function screenToWorld(sx, sy) {{
            var w = canvas.clientWidth, h = canvas.clientHeight;
            return {{ x: (sx - w/2) / cam.s - cam.x, y: (sy - h/2) / cam.s - cam.y }};
          }}
          function hitTest(sx, sy) {{
            var p = screenToWorld(sx, sy);
            for (var i = nodes.length - 1; i >= 0; i--) {{
              var n = nodes[i];
              var dx = p.x - n.x, dy = p.y - n.y;
              if (dx*dx + dy*dy <= 22*22) return n;
            }}
            return null;
          }}
          function fitView() {{
            if (!nodes.length) return;
            var minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
            nodes.forEach(function(n){{
              if (n.x < minX) minX = n.x; if (n.x > maxX) maxX = n.x;
              if (n.y < minY) minY = n.y; if (n.y > maxY) maxY = n.y;
            }});
            var w = canvas.clientWidth || 760, h = canvas.clientHeight || 540;
            var spanX = Math.max(120, maxX - minX + 160), spanY = Math.max(120, maxY - minY + 140);
            cam.s = Math.max(0.2, Math.min(1.6, Math.min(w / spanX, h / spanY)));
            cam.x = -(minX + maxX) / 2; cam.y = -(minY + maxY) / 2;
          }}
          function renderInspector(n) {{
            if (!inspector) return;
            if (!n) {{
              inspector.innerHTML = '<div class="sw-stat-label">Task Inspector</div><p class="dim" style="font-size:.84rem">Click any task node to inspect its state, dependencies, and jump to its detail page.</p>';
              return;
            }}
            var col = COLORS[n.state] || '#94a3b8';
            var deps = (n.parents || []).map(function(pid){{
              var p = byId[pid];
              return p ? '<div class="line" style="font-size:.8rem"><a href="/task/'+p.id+'">#'+p.id+' '+esc(p.title)+'</a> <span class="dim">['+esc(p.state)+']</span></div>' : '';
            }}).join('') || '<div class="dim" style="font-size:.8rem">Root task (no dependencies)</div>';
            inspector.innerHTML =
              '<div style="display:flex; justify-content:space-between; align-items:center; gap:.4rem">' +
                '<span class="sw-kg-pill" style="cursor:default"><span class="sw-kg-dot" style="background:'+col+'"></span>'+esc(n.state)+'</span>' +
                '<a href="/task/'+n.id+'" class="sw-btn sw-btn-primary" style="font-size:.76rem; padding:.18rem .5rem">Open Task #'+n.id+' &rarr;</a>' +
              '</div>' +
              '<div style="font-weight:700; font-size:1rem">#'+n.id+' '+esc(n.title)+'</div>' +
              '<div style="font-size:.8rem; color:var(--muted)">Agent: <b>'+esc(n.agent_type||'-')+'</b> &middot; Difficulty: <b>'+esc(n.difficulty)+'</b> &middot; Depth: <b>'+n.depth+'</b> &middot; Requeues: <b>'+n.requeue_count+'</b></div>' +
              '<div class="sw-stat-label" style="margin-top:.35rem">Depends on</div>' + deps;
          }}
          function draw() {{
            var w = canvas.clientWidth || 760, h = canvas.clientHeight || 540;
            var dark = document.documentElement.getAttribute('data-theme') === 'dark';
            ctx.clearRect(0, 0, w, h);
            ctx.save();
            ctx.translate(w/2, h/2);
            ctx.scale(cam.s, cam.s);
            ctx.translate(cam.x, cam.y);
            var focus = hovered || selected;
            edges.forEach(function(e){{
              var s = byId[e.src], t = byId[e.dst];
              if (!s || !t) return;
              var hi = focus && (e.src === focus.id || e.dst === focus.id);
              ctx.beginPath(); ctx.moveTo(s.x, s.y); ctx.lineTo(t.x, t.y);
              ctx.strokeStyle = hi ? (dark ? '#7dd3fc' : '#0284c7') : (dark ? 'rgba(148,163,184,0.3)' : 'rgba(100,116,139,0.35)');
              ctx.lineWidth = (hi ? 2.0 : 1.0) / cam.s;
              ctx.stroke();
              var ang = Math.atan2(t.y - s.y, t.x - s.x);
              var ax = t.x - Math.cos(ang) * 18, ay = t.y - Math.sin(ang) * 18;
              var al = 7 / cam.s;
              ctx.beginPath(); ctx.moveTo(ax, ay);
              ctx.lineTo(ax - al*Math.cos(ang - 0.42), ay - al*Math.sin(ang - 0.42));
              ctx.lineTo(ax - al*Math.cos(ang + 0.42), ay - al*Math.sin(ang + 0.42));
              ctx.closePath(); ctx.fillStyle = ctx.strokeStyle; ctx.fill();
            }});
            nodes.forEach(function(n){{
              var col = COLORS[n.state] || '#94a3b8';
              ctx.beginPath(); ctx.arc(n.x, n.y, 14, 0, Math.PI * 2);
              ctx.fillStyle = col; ctx.fill();
              if (n === selected || n === hovered) {{
                ctx.lineWidth = 2.6 / cam.s; ctx.strokeStyle = dark ? '#fff' : '#0f172a'; ctx.stroke();
              }}
              ctx.font = (10 / cam.s) + 'px system-ui, sans-serif';
              ctx.fillStyle = '#0b111b'; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
              ctx.fillText('#' + n.id, n.x, n.y);
              if (cam.s >= 0.7 || n === selected || n === hovered) {{
                var lbl = n.title.length > 24 ? n.title.slice(0, 22) + '...' : n.title;
                ctx.fillStyle = dark ? '#e2e8f0' : '#0f172a'; ctx.textBaseline = 'top';
                ctx.fillText(lbl, n.x, n.y + 18);
              }}
            }});
            ctx.restore();
            requestAnimationFrame(draw);
          }}
          canvas.addEventListener('mousedown', function(ev){{
            var r = canvas.getBoundingClientRect();
            var sx = ev.clientX - r.left, sy = ev.clientY - r.top;
            var hit = hitTest(sx, sy);
            if (hit) {{ selected = hit; renderInspector(hit); }}
            else {{ panning = true; dragStart = {{x: sx, y: sy, cx: cam.x, cy: cam.y}}; }}
          }});
          window.addEventListener('mousemove', function(ev){{
            var r = canvas.getBoundingClientRect();
            var sx = ev.clientX - r.left, sy = ev.clientY - r.top;
            if (panning) {{ cam.x = dragStart.cx + (sx - dragStart.x)/cam.s; cam.y = dragStart.cy + (sy - dragStart.y)/cam.s; }}
            else {{ hovered = hitTest(sx, sy); canvas.style.cursor = hovered ? 'pointer' : 'grab'; }}
          }});
          window.addEventListener('mouseup', function(){{ panning = false; }});
          canvas.addEventListener('wheel', function(ev){{
            ev.preventDefault();
            cam.s = Math.max(0.2, Math.min(3.0, cam.s * (ev.deltaY < 0 ? 1.14 : 0.88)));
          }}, {{passive: false}});
          var zIn = document.getElementById('dag-zoom-in'), zOut = document.getElementById('dag-zoom-out'), zFit = document.getElementById('dag-fit');
          if (zIn) zIn.addEventListener('click', function(){{ cam.s = Math.min(3.0, cam.s * 1.25); }});
          if (zOut) zOut.addEventListener('click', function(){{ cam.s = Math.max(0.2, cam.s * 0.8); }});
          if (zFit) zFit.addEventListener('click', fitView);

          fetch('/dag/api').then(function(r){{ return r.json(); }}).then(function(d){{
            var layers = {{}};
            (d.nodes || []).forEach(function(n){{
              layers[n.depth] = layers[n.depth] || [];
              layers[n.depth].push(n);
            }});
            nodes = [];
            Object.keys(layers).map(Number).sort(function(a,b){{ return a-b; }}).forEach(function(depth){{
              var row = layers[depth];
              var spacingX = 150, spacingY = 110;
              var startX = -((row.length - 1) * spacingX) / 2;
              row.forEach(function(n, idx){{
                var item = Object.assign({{}}, n, {{ x: startX + idx * spacingX, y: depth * spacingY }});
                nodes.push(item); byId[item.id] = item;
              }});
            }});
            edges = d.edges || [];
            fitView();
            if (nodes.length) {{ selected = nodes[0]; renderInspector(nodes[0]); }}
            requestAnimationFrame(draw);
          }}).catch(function(){{}});
        }})();
        </script>
        """
        return _base_html("dag") + (
            f"<div class='sw-card' style='display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:.75rem'>"
            f"<div><h1 style='margin:0'>Task Dependency DAG</h1>"
            f"<p class='dim' style='margin:.2rem 0 0'>{n_nodes} tasks &middot; {n_edges} dependency edges &middot; max depth {max_d}</p></div>"
            f"<div class='sw-fields'>{legend}</div></div>"
            f"<div class='sw-card'>"
            f"<div class='sw-kg-toolbar'><div class='dim' style='font-size:.82rem'>Layered top-to-bottom by DAG depth from roots. Click a node to inspect.</div>"
            f"<div class='sw-fields'>"
            f"<button type='button' id='dag-zoom-in' class='sw-btn'>+</button>"
            f"<button type='button' id='dag-zoom-out' class='sw-btn'>&minus;</button>"
            f"<button type='button' id='dag-fit' class='sw-btn'>Fit</button>"
            f"</div></div>"
            f"<div class='sw-kg-stage'>"
            f"<div class='sw-kg-canvas-wrap'><canvas id='dag-canvas'></canvas></div>"
            f"<aside id='dag-inspector' class='sw-kg-inspector'>"
            f"<div class='sw-stat-label'>Task Inspector</div>"
            f"<p class='dim' style='font-size:.84rem'>Click any task node to inspect its state, dependencies, and open its detail page.</p>"
            f"</aside></div></div>"
        ) + _end_html(auto_refresh=False) + dag_script

    @app.get("/agents", response_class=HTMLResponse)
    def agents(request: Request, status: str = "") -> str:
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

        def _fmt_dur(secs: int) -> str:
            s = max(0, int(secs))
            if s < 60:
                return f"{s}s"
            if s < 3600:
                return f"{s // 60}m {s % 60:02d}s"
            return f"{s // 3600}h {(s % 3600) // 60:02d}m"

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
                    feed_html = (
                        f"<div class='sw-agent-feed'>{older_lines}</div>"
                        if older_lines
                        else ""
                    )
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
                    body_html = (
                        "<div class='sw-agent-task'><span class='dim'>Idle &mdash; waiting for ready queued tasks</span></div>"
                    )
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

    def _run_memory_search(
        q: str,
        k: int = 10,
        agent_type: str = "",
        max_distance: str = "",
    ) -> tuple[list[dict[str, Any]], float, str | None]:
        """Run semantic search against ChromaDB, returning (hits, elapsed_ms, error)."""
        q_clean = (q or "").strip()
        if not q_clean:
            return [], 0.0, None
        if vectors is None:
            return [], 0.0, "Vector store is not enabled on this daemon."
        eff_k = max(1, min(50, int(k or 10)))
        eff_dist: float | None = None
        if (max_distance or "").strip():
            try:
                eff_dist = float(max_distance)
            except ValueError:
                eff_dist = None
        t0 = time.perf_counter()
        try:
            hits = vectors.search(
                q_clean,
                k=eff_k,
                max_distance=eff_dist,
                agent_type=(agent_type or "").strip() or None,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return hits, elapsed_ms, None
        except Exception as exc:  # noqa: BLE001
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return [], elapsed_ms, f"{type(exc).__name__}: {exc}"

    @app.get("/memory/api")
    def memory_api(q: str = "", k: int = 10, agent_type: str = "", max_distance: str = "") -> Response:
        hits, elapsed_ms, err = _run_memory_search(q, k=k, agent_type=agent_type, max_distance=max_distance)
        chunk_count = vectors.count() if vectors is not None else 0
        payload = {
            "ok": err is None,
            "query": q,
            "indexed_chunks": chunk_count,
            "count": len(hits),
            "elapsed_ms": round(elapsed_ms, 1),
            "hits": hits,
            "error": err,
        }
        return Response(
            json.dumps(payload),
            media_type="application/json",
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/memory/kg/api")
    def memory_kg_api(q: str = "", kind: str = "", limit: int = 30) -> Response:
        return Response(
            json.dumps(store.query_kg(query=q, kind=kind, limit=limit)),
            media_type="application/json",
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/memory/kg/graph")
    def memory_kg_graph(q: str = "", kind: str = "", limit: int = 140) -> Response:
        return Response(
            json.dumps(store.get_kg_graph(query=q, kind=kind, limit=limit)),
            media_type="application/json",
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/memory", response_class=HTMLResponse)
    def memory(
        request: Request,
        tab: str = "semantic",
        q: str = "",
        k: int = 10,
        agent_type: str = "",
        max_distance: str = "",
        kind: str = "",
    ) -> str:
        from urllib.parse import quote_plus
        from ..store.kg import KG_NODE_KINDS

        active_tab = "graph" if (tab or "").strip().lower() == "graph" else "semantic"
        kg_st = store.kg_stats()
        tab_bar = (
            f"<div class='sw-fields'>"
            f"<a href='/memory' class='sw-btn{' sw-btn-primary' if active_tab == 'semantic' else ''}'>Semantic Search</a>"
            f"<a href='/memory?tab=graph' class='sw-btn{' sw-btn-primary' if active_tab == 'graph' else ''}'>"
            f"Knowledge Graph ({kg_st['nodes']} nodes &middot; {kg_st['edges']} edges)</a>"
            f"</div>"
        )

        if active_tab == "graph":
            kg_res = store.query_kg(query=q, kind=kind, limit=50)
            by_kind = kg_st.get("by_kind") or {}
            kind_summary = " &middot; ".join(
                f"{k_name}: {by_kind.get(k_name, 0)}" for k_name in KG_NODE_KINDS if by_kind.get(k_name, 0)
            ) or "populated automatically as tasks are verified"
            kg_kpi = (
                f"<div class='sw-kpi-grid'>"
                f"<div class='sw-card sw-kpi kpi-ok' style='margin:0'><div class='sw-stat-label'>Canonical Entities</div>"
                f"<div class='sw-stat-value ok'>{kg_st['nodes']:,}</div><small>{kind_summary}</small></div>"
                f"<div class='sw-card sw-kpi kpi-gold' style='margin:0'><div class='sw-stat-label'>Typed Relations</div>"
                f"<div class='sw-stat-value'>{kg_st['edges']:,}</div><small>ASSUMES · PROVES · CITES · IMPLEMENTS</small></div>"
                f"<div class='sw-card sw-kpi' style='margin:0'><div class='sw-stat-label'>Symbols &amp; Theorems</div>"
                f"<div class='sw-stat-value'>{by_kind.get('Symbol', 0) + by_kind.get('Theorem', 0):,}</div>"
                f"<small>{by_kind.get('Symbol', 0)} symbols · {by_kind.get('Theorem', 0)} theorems</small></div>"
                f"<div class='sw-card sw-kpi' style='margin:0'><div class='sw-stat-label'>Algorithms &amp; Citations</div>"
                f"<div class='sw-stat-value'>{by_kind.get('Algorithm', 0) + by_kind.get('Citation', 0):,}</div>"
                f"<small>{by_kind.get('Algorithm', 0)} algorithms · {by_kind.get('Citation', 0)} citations</small></div>"
                f"</div>"
            )
            kind_opts = "".join(
                f"<option value='{k_name}'{' selected' if k_name.lower() == (kind or '').lower() else ''}>{k_name} ({by_kind.get(k_name, 0)})</option>"
                for k_name in KG_NODE_KINDS
            )
            clear_kg = " <a href='/memory?tab=graph' class='sw-btn'>Clear</a>" if (q.strip() or kind) else ""
            kg_search = (
                f"<div class='sw-card'><form class='sw-fields' method='get' action='/memory'>"
                f"<input type='hidden' name='tab' value='graph'>"
                f"<input type='search' name='q' value='{_escape(q)}' placeholder='Filter entities by symbol, theorem, algorithm, or summary...' style='flex:1; min-width:260px'>"
                f"<label>Kind:</label><select name='kind'><option value=''>all</option>{kind_opts}</select>"
                f"<button class='sw-btn sw-btn-primary'>Filter</button>{clear_kg}</form></div>"
            )
            kind_pill_cls = {
                "Symbol": "chip-research",
                "Theorem": "chip-planner",
                "Algorithm": "chip-code",
                "Assumption": "chip-reviewer",
                "Experiment": "chip-extraction",
                "Citation": "chip-synthesis",
            }
            entity_cards: list[str] = []
            for n in kg_res["nodes"]:
                k_cls = kind_pill_cls.get(n["kind"], "")
                src_link = (
                    f"<a href='/task/{n['source_task_id']}' style='font-size:.8rem'>task #{n['source_task_id']}</a>"
                    if n.get("source_task_id") is not None
                    else ""
                )
                rel_lines: list[str] = []
                for e in n.get("outgoing") or []:
                    det = f" <span class='dim'>({ _escape(e['detail']) })</span>" if e.get("detail") else ""
                    rel_lines.append(
                        f"<div class='line'><span class='pill state-running'>{_escape(e['relation'])}</span> &rarr; "
                        f"<a href='/memory?tab=graph&q={quote_plus(e['target'])}'><b>{_escape(e['target'])}</b></a> "
                        f"<span class='dim'>[{_escape(e['target_kind'])}]</span>{det}</div>"
                    )
                for e in n.get("incoming") or []:
                    det = f" <span class='dim'>({ _escape(e['detail']) })</span>" if e.get("detail") else ""
                    rel_lines.append(
                        f"<div class='line'><a href='/memory?tab=graph&q={quote_plus(e['source'])}'><b>{_escape(e['source'])}</b></a> "
                        f"<span class='dim'>[{_escape(e['source_kind'])}]</span> "
                        f"<span class='pill state-queued'>{_escape(e['relation'])}</span> &rarr; this{det}</div>"
                    )
                edges_block = (
                    f"<div class='sw-agent-feed' style='margin-top:.5rem'>{''.join(rel_lines)}</div>"
                    if rel_lines
                    else ""
                )
                summ_html = _highlight_terms(n["summary"], q) if q.strip() else _escape(n["summary"])
                entity_cards.append(
                    f"<div class='sw-card' style='margin:0'>"
                    f"<div style='display:flex; justify-content:space-between; align-items:center; gap:.5rem; flex-wrap:wrap'>"
                    f"<div style='display:flex; align-items:center; gap:.5rem; flex-wrap:wrap'>"
                    f"<span class='chip {k_cls}'>{_escape(n['kind'])}</span>"
                    f"<b style='font-size:1rem'>{_escape(n['name'])}</b></div>"
                    f"{src_link}</div>"
                    f"<p style='margin:.45rem 0 0; color:var(--ink)'>{summ_html or '<span class=\"dim\">(no summary)</span>'}</p>"
                    f"{edges_block}</div>"
                )
            kg_body = (
                f"<div class='sw-agent-grid'>{''.join(entity_cards)}</div>"
                if entity_cards
                else "<div class='sw-card'><p class='sw-empty'>No matching knowledge graph entities yet. Entities are extracted automatically whenever tasks pass orchestrator verification.</p></div>"
            )
            graph_qs = f"q={quote_plus(q)}&kind={quote_plus(kind)}&limit=140"
            kind_colors_js = json.dumps(
                {
                    "Symbol": "#38bdf8",
                    "Theorem": "#c084fc",
                    "Algorithm": "#34d399",
                    "Assumption": "#fbbf24",
                    "Experiment": "#22d3ee",
                    "Citation": "#818cf8",
                }
            )
            legend_pills = "".join(
                f"<button type='button' class='sw-kg-pill' data-kg-kind='{k_name}'>"
                f"<span class='sw-kg-dot' style='background:{col}'></span>{k_name}</button>"
                for k_name, col in (
                    ("Symbol", "#38bdf8"),
                    ("Theorem", "#c084fc"),
                    ("Algorithm", "#34d399"),
                    ("Assumption", "#fbbf24"),
                    ("Experiment", "#22d3ee"),
                    ("Citation", "#818cf8"),
                )
            )
            graph_card = (
                f"<div class='sw-card'>"
                f"<div class='sw-kg-toolbar'>"
                f"<div class='sw-fields'>{legend_pills}</div>"
                f"<div class='sw-fields'>"
                f"<input id='kg-hl' type='search' placeholder='Highlight node...' style='width:165px; font-size:.8rem'>"
                f"<button type='button' id='kg-zoom-in' class='sw-btn' title='Zoom in'>+</button>"
                f"<button type='button' id='kg-zoom-out' class='sw-btn' title='Zoom out'>&minus;</button>"
                f"<button type='button' id='kg-fit' class='sw-btn'>Fit</button>"
                f"</div></div>"
                f"<div class='sw-kg-stage'>"
                f"<div class='sw-kg-canvas-wrap'><canvas id='kg-canvas'></canvas></div>"
                f"<aside id='kg-inspector' class='sw-kg-inspector'>"
                f"<div class='sw-stat-label'>Node Inspector</div>"
                f"<p class='dim' style='font-size:.84rem'>Click any node to inspect its canonical definition, source task, and 1-hop typed relations. Drag nodes to rearrange, scroll to zoom, or hover to isolate a neighborhood.</p>"
                f"</aside></div></div>"
                if kg_st["nodes"] > 0
                else ""
            )
            graph_script = (
                f"""
                <script>
                (function(){{
                  var canvas = document.getElementById('kg-canvas');
                  if (!canvas) return;
                  var ctx = canvas.getContext('2d');
                  var inspector = document.getElementById('kg-inspector');
                  var hlInput = document.getElementById('kg-hl');
                  var COLORS = {kind_colors_js};
                  var hiddenKinds = {{}};
                  var nodes = [], edges = [], byId = {{}};
                  var cam = {{x: 0, y: 0, s: 1}};
                  var hovered = null, selected = null, dragging = null, panning = false;
                  var dragStart = {{x: 0, y: 0, cx: 0, cy: 0}};
                  var alpha = 1.0, hlTerm = '';

                  function esc(s) {{
                    return String(s||'').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');
                  }}
                  function resize() {{
                    var dpr = window.devicePixelRatio || 1;
                    var w = canvas.clientWidth || 720;
                    var h = canvas.clientHeight || 520;
                    canvas.width = Math.round(w * dpr);
                    canvas.height = Math.round(h * dpr);
                    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
                  }}
                  resize();
                  window.addEventListener('resize', resize);

                  function nodeRadius(n) {{
                    return Math.min(20, 7 + Math.sqrt(n.degree || 0) * 3.2);
                  }}
                  function isVisible(n) {{ return !hiddenKinds[n.kind]; }}
                  function screenToWorld(sx, sy) {{
                    var w = canvas.clientWidth, h = canvas.clientHeight;
                    return {{ x: (sx - w/2) / cam.s - cam.x, y: (sy - h/2) / cam.s - cam.y }};
                  }}
                  function worldToScreen(wx, wy) {{
                    var w = canvas.clientWidth, h = canvas.clientHeight;
                    return {{ x: (wx + cam.x) * cam.s + w/2, y: (wy + cam.y) * cam.s + h/2 }};
                  }}
                  function hitTest(sx, sy) {{
                    var p = screenToWorld(sx, sy);
                    for (var i = nodes.length - 1; i >= 0; i--) {{
                      var n = nodes[i];
                      if (!isVisible(n)) continue;
                      var r = nodeRadius(n) + 4 / cam.s;
                      var dx = p.x - n.x, dy = p.y - n.y;
                      if (dx*dx + dy*dy <= r*r) return n;
                    }}
                    return null;
                  }}
                  function fitView() {{
                    var vis = nodes.filter(isVisible);
                    if (!vis.length) return;
                    var minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
                    vis.forEach(function(n){{
                      if (n.x < minX) minX = n.x; if (n.x > maxX) maxX = n.x;
                      if (n.y < minY) minY = n.y; if (n.y > maxY) maxY = n.y;
                    }});
                    var w = canvas.clientWidth || 720, h = canvas.clientHeight || 520;
                    var spanX = Math.max(80, maxX - minX + 100);
                    var spanY = Math.max(80, maxY - minY + 100);
                    cam.s = Math.max(0.25, Math.min(2.0, Math.min(w / spanX, h / spanY)));
                    cam.x = -(minX + maxX) / 2;
                    cam.y = -(minY + maxY) / 2;
                  }}
                  function renderInspector(n) {{
                    if (!inspector) return;
                    if (!n) {{
                      inspector.innerHTML = '<div class="sw-stat-label">Node Inspector</div><p class="dim" style="font-size:.84rem">Click any node to inspect its canonical definition, source task, and 1-hop typed relations.</p>';
                      return;
                    }}
                    var col = COLORS[n.kind] || '#94a3b8';
                    var outE = edges.filter(function(e){{ return e.src_id === n.id && byId[e.dst_id]; }});
                    var inE  = edges.filter(function(e){{ return e.dst_id === n.id && byId[e.src_id]; }});
                    var taskLink = n.source_task_id != null ? '<a href="/task/'+n.source_task_id+'" class="sw-btn" style="font-size:.75rem; padding:.15rem .45rem">Task #'+n.source_task_id+' &rarr;</a>' : '';
                    var relHtml = '';
                    if (outE.length) {{
                      relHtml += '<div class="sw-stat-label" style="margin-top:.35rem">Outgoing ('+outE.length+')</div>';
                      relHtml += outE.map(function(e){{
                        var nb = byId[e.dst_id];
                        var rcls = e.relation === 'CONTRADICTS' ? 'bad' : 'state-running';
                        return '<div class="line" style="font-size:.8rem"><span class="pill '+rcls+'">'+esc(e.relation)+'</span> &rarr; <a href="#" data-focus-id="'+nb.id+'"><b>'+esc(nb.name)+'</b></a> <span class="dim">['+esc(nb.kind)+']</span>'+(e.detail?'<div class="dim" style="font-size:.75rem">'+esc(e.detail)+'</div>':'')+'</div>';
                      }}).join('');
                    }}
                    if (inE.length) {{
                      relHtml += '<div class="sw-stat-label" style="margin-top:.35rem">Incoming ('+inE.length+')</div>';
                      relHtml += inE.map(function(e){{
                        var nb = byId[e.src_id];
                        var rcls = e.relation === 'CONTRADICTS' ? 'bad' : 'state-queued';
                        return '<div class="line" style="font-size:.8rem"><a href="#" data-focus-id="'+nb.id+'"><b>'+esc(nb.name)+'</b></a> <span class="pill '+rcls+'">'+esc(e.relation)+'</span> &rarr; this'+(e.detail?'<div class="dim" style="font-size:.75rem">'+esc(e.detail)+'</div>':'')+'</div>';
                      }}).join('');
                    }}
                    if (!relHtml) relHtml = '<div class="dim" style="font-size:.8rem">No connected edges in current view.</div>';
                    inspector.innerHTML =
                      '<div style="display:flex; justify-content:space-between; align-items:center; gap:.4rem; flex-wrap:wrap">' +
                        '<span class="sw-kg-pill" style="cursor:default"><span class="sw-kg-dot" style="background:'+col+'"></span>'+esc(n.kind)+'</span>' +
                        taskLink +
                      '</div>' +
                      '<div style="font-weight:700; font-size:1.02rem; word-break:break-word">'+esc(n.name)+'</div>' +
                      '<div style="font-size:.84rem; color:var(--ink); line-height:1.45">'+esc(n.summary || '(no summary)')+'</div>' +
                      '<div style="font-size:.76rem; color:var(--muted)">Degree: '+(n.degree||0)+'</div>' +
                      relHtml;
                    inspector.querySelectorAll('[data-focus-id]').forEach(function(a){{
                      a.addEventListener('click', function(ev){{
                        ev.preventDefault();
                        var target = byId[parseInt(a.getAttribute('data-focus-id'), 10)];
                        if (target) {{
                          selected = target;
                          cam.x = -target.x; cam.y = -target.y;
                          if (cam.s < 1.1) cam.s = 1.25;
                          renderInspector(target);
                        }}
                      }});
                    }});
                  }}

                  function stepPhysics() {{
                    if (alpha < 0.008) return;
                    var vis = nodes.filter(isVisible);
                    var nLen = vis.length;
                    var rep = 2600;
                    for (var i = 0; i < nLen; i++) {{
                      var a = vis[i];
                      for (var j = i + 1; j < nLen; j++) {{
                        var b = vis[j];
                        var dx = b.x - a.x, dy = b.y - a.y;
                        var d2 = dx*dx + dy*dy + 25;
                        var f = (rep * alpha) / d2;
                        var d = Math.sqrt(d2);
                        var fx = (dx / d) * f, fy = (dy / d) * f;
                        a.vx -= fx; a.vy -= fy;
                        b.vx += fx; b.vy += fy;
                      }}
                    }}
                    var springLen = 92;
                    for (var k = 0; k < edges.length; k++) {{
                      var e = edges[k];
                      var s = byId[e.src_id], t = byId[e.dst_id];
                      if (!s || !t || !isVisible(s) || !isVisible(t)) continue;
                      var dx = t.x - s.x, dy = t.y - s.y;
                      var d = Math.sqrt(dx*dx + dy*dy) || 1;
                      var pull = (d - springLen) * 0.035 * alpha;
                      var fx = (dx / d) * pull, fy = (dy / d) * pull;
                      s.vx += fx; s.vy += fy;
                      t.vx -= fx; t.vy -= fy;
                    }}
                    for (var i = 0; i < nLen; i++) {{
                      var n = vis[i];
                      if (n.pinned) {{ n.vx = 0; n.vy = 0; continue; }}
                      n.vx -= n.x * 0.008 * alpha;
                      n.vy -= n.y * 0.008 * alpha;
                      n.vx *= 0.82; n.vy *= 0.82;
                      var sp = Math.sqrt(n.vx*n.vx + n.vy*n.vy);
                      if (sp > 18) {{ n.vx = (n.vx / sp) * 18; n.vy = (n.vy / sp) * 18; }}
                      n.x += n.vx; n.y += n.vy;
                    }}
                    alpha *= 0.988;
                  }}

                  function draw() {{
                    stepPhysics();
                    var w = canvas.clientWidth || 720, h = canvas.clientHeight || 520;
                    var dark = document.documentElement.getAttribute('data-theme') === 'dark';
                    ctx.clearRect(0, 0, w, h);

                    var focus = hovered || selected;
                    var focusSet = null;
                    if (focus) {{
                      focusSet = {{}};
                      focusSet[focus.id] = true;
                      edges.forEach(function(e){{
                        if (e.src_id === focus.id) focusSet[e.dst_id] = true;
                        if (e.dst_id === focus.id) focusSet[e.src_id] = true;
                      }});
                    }}

                    ctx.save();
                    ctx.translate(w/2, h/2);
                    ctx.scale(cam.s, cam.s);
                    ctx.translate(cam.x, cam.y);

                    // Draw edges
                    for (var k = 0; k < edges.length; k++) {{
                      var e = edges[k];
                      var s = byId[e.src_id], t = byId[e.dst_id];
                      if (!s || !t || !isVisible(s) || !isVisible(t)) continue;
                      var isFocusEdge = focus && (e.src_id === focus.id || e.dst_id === focus.id);
                      var isContra = e.relation === 'CONTRADICTS';
                      ctx.beginPath();
                      ctx.moveTo(s.x, s.y);
                      ctx.lineTo(t.x, t.y);
                      if (isContra) {{
                        ctx.strokeStyle = isFocusEdge ? '#f87171' : (focus ? 'rgba(248,113,113,0.18)' : 'rgba(248,113,113,0.65)');
                      }} else if (isFocusEdge) {{
                        ctx.strokeStyle = dark ? 'rgba(125,211,252,0.85)' : 'rgba(2,132,199,0.85)';
                      }} else {{
                        ctx.strokeStyle = focus ? (dark ? 'rgba(148,163,184,0.08)' : 'rgba(100,116,139,0.08)') : (dark ? 'rgba(148,163,184,0.28)' : 'rgba(100,116,139,0.28)');
                      }}
                      ctx.lineWidth = (isFocusEdge ? 1.8 : 1.0) / cam.s;
                      ctx.stroke();

                      // Arrowhead on focused edges or zoomed-in view
                      if (isFocusEdge || cam.s > 0.85) {{
                        var ang = Math.atan2(t.y - s.y, t.x - s.x);
                        var tr = nodeRadius(t) + 2;
                        var ax = t.x - Math.cos(ang) * tr;
                        var ay = t.y - Math.sin(ang) * tr;
                        var al = (isFocusEdge ? 8 : 6) / cam.s;
                        ctx.beginPath();
                        ctx.moveTo(ax, ay);
                        ctx.lineTo(ax - al*Math.cos(ang - 0.42), ay - al*Math.sin(ang - 0.42));
                        ctx.lineTo(ax - al*Math.cos(ang + 0.42), ay - al*Math.sin(ang + 0.42));
                        ctx.closePath();
                        ctx.fillStyle = ctx.strokeStyle;
                        ctx.fill();
                      }}
                      // Edge relation label on focused edges
                      if (isFocusEdge) {{
                        var mx = (s.x + t.x) / 2, my = (s.y + t.y) / 2;
                        ctx.font = (10 / cam.s) + 'px system-ui, sans-serif';
                        ctx.fillStyle = isContra ? '#f87171' : (dark ? '#bae6fd' : '#0369a1');
                        ctx.textAlign = 'center';
                        ctx.fillText(e.relation, mx, my - 3 / cam.s);
                      }}
                    }}

                    // Draw nodes
                    var qLow = hlTerm.trim().toLowerCase();
                    for (var i = 0; i < nodes.length; i++) {{
                      var n = nodes[i];
                      if (!isVisible(n)) continue;
                      var r = nodeRadius(n);
                      var col = COLORS[n.kind] || '#94a3b8';
                      var matched = qLow && ((n.name||'').toLowerCase().indexOf(qLow) !== -1 || (n.summary||'').toLowerCase().indexOf(qLow) !== -1);
                      var dimmed = (focusSet && !focusSet[n.id]) || (qLow && !matched && !focusSet);

                      ctx.globalAlpha = dimmed ? 0.16 : 1.0;
                      ctx.beginPath();
                      ctx.arc(n.x, n.y, r, 0, Math.PI * 2);
                      ctx.fillStyle = col;
                      ctx.fill();
                      if (n === selected || n === hovered || matched) {{
                        ctx.lineWidth = 2.6 / cam.s;
                        ctx.strokeStyle = matched ? '#fef08a' : (dark ? '#ffffff' : '#0f172a');
                        ctx.stroke();
                      }}

                      // Label for hubs, focused/matched nodes, or zoomed-in views
                      if (!dimmed && (n === selected || n === hovered || matched || focusSet || n.degree >= 4 || cam.s >= 1.05)) {{
                        var lbl = n.name.length > 26 ? n.name.slice(0, 24) + '...' : n.name;
                        ctx.font = ((n === selected || n === hovered ? 12 : 10.5) / cam.s) + 'px system-ui, sans-serif';
                        ctx.fillStyle = dark ? '#e2e8f0' : '#0f172a';
                        ctx.textAlign = 'center';
                        ctx.fillText(lbl, n.x, n.y + r + 11 / cam.s);
                      }}
                      ctx.globalAlpha = 1.0;
                    }}
                    ctx.restore();
                    requestAnimationFrame(draw);
                  }}

                  canvas.addEventListener('mousedown', function(ev){{
                    var rect = canvas.getBoundingClientRect();
                    var sx = ev.clientX - rect.left, sy = ev.clientY - rect.top;
                    var hit = hitTest(sx, sy);
                    if (hit) {{
                      dragging = hit;
                      hit.pinned = true;
                      selected = hit;
                      renderInspector(hit);
                      alpha = Math.max(alpha, 0.25);
                    }} else {{
                      panning = true;
                      dragStart = {{x: sx, y: sy, cx: cam.x, cy: cam.y}};
                    }}
                    canvas.classList.add('dragging');
                  }});
                  window.addEventListener('mousemove', function(ev){{
                    var rect = canvas.getBoundingClientRect();
                    var sx = ev.clientX - rect.left, sy = ev.clientY - rect.top;
                    if (dragging) {{
                      var p = screenToWorld(sx, sy);
                      dragging.x = p.x; dragging.y = p.y;
                      alpha = Math.max(alpha, 0.2);
                    }} else if (panning) {{
                      cam.x = dragStart.cx + (sx - dragStart.x) / cam.s;
                      cam.y = dragStart.cy + (sy - dragStart.y) / cam.s;
                    }} else {{
                      hovered = hitTest(sx, sy);
                      canvas.style.cursor = hovered ? 'pointer' : 'grab';
                    }}
                  }});
                  window.addEventListener('mouseup', function(){{
                    dragging = null; panning = false;
                    canvas.classList.remove('dragging');
                  }});
                  canvas.addEventListener('dblclick', function(ev){{
                    var rect = canvas.getBoundingClientRect();
                    var hit = hitTest(ev.clientX - rect.left, ev.clientY - rect.top);
                    if (hit) {{ hit.pinned = false; alpha = Math.max(alpha, 0.35); }}
                  }});
                  canvas.addEventListener('wheel', function(ev){{
                    ev.preventDefault();
                    var factor = ev.deltaY < 0 ? 1.14 : 0.88;
                    cam.s = Math.max(0.2, Math.min(3.5, cam.s * factor));
                  }}, {{passive: false}});

                  document.querySelectorAll('[data-kg-kind]').forEach(function(btn){{
                    btn.addEventListener('click', function(){{
                      var k = btn.getAttribute('data-kg-kind');
                      hiddenKinds[k] = !hiddenKinds[k];
                      btn.classList.toggle('off', !!hiddenKinds[k]);
                      alpha = Math.max(alpha, 0.25);
                    }});
                  }});
                  if (hlInput) hlInput.addEventListener('input', function(){{ hlTerm = hlInput.value || ''; }});
                  var zIn = document.getElementById('kg-zoom-in');
                  var zOut = document.getElementById('kg-zoom-out');
                  var zFit = document.getElementById('kg-fit');
                  if (zIn) zIn.addEventListener('click', function(){{ cam.s = Math.min(3.5, cam.s * 1.25); }});
                  if (zOut) zOut.addEventListener('click', function(){{ cam.s = Math.max(0.2, cam.s * 0.8); }});
                  if (zFit) zFit.addEventListener('click', fitView);

                  fetch('/memory/kg/graph?{graph_qs}').then(function(r){{ return r.json(); }}).then(function(d){{
                    nodes = (d.nodes || []).map(function(n, idx){{
                      var ang = (idx / Math.max(1, (d.nodes||[]).length)) * Math.PI * 2;
                      var rad = 60 + (idx % 7) * 32;
                      return Object.assign({{}}, n, {{ x: Math.cos(ang)*rad, y: Math.sin(ang)*rad, vx: 0, vy: 0, pinned: false }});
                    }});
                    byId = {{}};
                    nodes.forEach(function(n){{ byId[n.id] = n; }});
                    edges = d.edges || [];
                    // Warm-start physics so initial view is already nicely clustered
                    for (var t = 0; t < 90; t++) stepPhysics();
                    fitView();
                    if (nodes.length) {{ selected = nodes[0]; renderInspector(nodes[0]); }}
                    requestAnimationFrame(draw);
                  }}).catch(function(){{}});
                }})();
                </script>
                """
                if kg_st["nodes"] > 0
                else ""
            )
            return _base_html("memory") + (
                f"<div class='sw-card' style='display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:.75rem'>"
                f"<div><h1 style='margin:0'>Verified Memory Explorer</h1>"
                f"<p class='dim' style='margin:.2rem 0 0'>Typed Research Knowledge Graph queried by agents via <code>query_graph</code>.</p></div>"
                f"{tab_bar}</div>"
                f"{kg_kpi}{kg_search}{graph_card}{kg_body}"
            ) + _end_html(auto_refresh=False) + graph_script

        verified_tasks = store.get_tasks(["verified"])
        chunk_count = vectors.count() if vectors is not None else 0
        default_dist = getattr(vectors, "max_distance", None) if vectors is not None else None
        chunk_chars = getattr(vectors, "chunk_chars", 1500) if vectors is not None else 0
        chunk_overlap = getattr(vectors, "chunk_overlap", 200) if vectors is not None else 0

        kpi_strip = (
            f"<div class='sw-kpi-grid'>"
            f"<div class='sw-card sw-kpi kpi-ok' style='margin:0'><div class='sw-stat-label'>Indexed Chunks</div>"
            f"<div class='sw-stat-value ok'>{chunk_count:,}</div><small>in ChromaDB vector store</small></div>"
            f"<div class='sw-card sw-kpi' style='margin:0'><div class='sw-stat-label'>Verified Tasks</div>"
            f"<div class='sw-stat-value'>{len(verified_tasks):,}</div><small>eligible for semantic memory</small></div>"
            f"<div class='sw-card sw-kpi' style='margin:0'><div class='sw-stat-label'>Chunking</div>"
            f"<div class='sw-stat-value'>{chunk_chars:,}</div><small>{chunk_overlap} char overlap</small></div>"
            f"<div class='sw-card sw-kpi kpi-gold' style='margin:0'><div class='sw-stat-label'>Default Cutoff</div>"
            f"<div class='sw-stat-value'>{'&le; ' + f'{default_dist:.2f}' if default_dist is not None else 'none'}</div><small>cosine distance</small></div>"
            f"</div>"
        )

        seen_types = sorted({t.required_agent_type for t in verified_tasks if t.required_agent_type})
        configured_types = [str(at.get("id")) for at in (store.get_agent_types() or []) if isinstance(at, dict) and at.get("id")]
        all_types = sorted(set(seen_types) | set(configured_types) | {"research", "planner", "code", "reviewer"})
        at_opts = "".join(
            f"<option value='{_escape(at)}'{' selected' if at == agent_type else ''}>{_escape(at)}</option>"
            for at in all_types
        )
        k_opts = "".join(
            f"<option value='{val}'{' selected' if int(k or 10) == val else ''}>{val}</option>"
            for val in (5, 10, 20, 50)
        )
        dist_choices = [
            ("", f"Default ({default_dist:.2f})" if default_dist is not None else "Default (all)"),
            ("0.50", "Strict (<= 0.50)"),
            ("0.75", "Standard (<= 0.75)"),
            ("1.00", "Relaxed (<= 1.00)"),
            ("2.00", "All (<= 2.00)"),
        ]
        dist_opts = "".join(
            f"<option value='{val}'{' selected' if val == (max_distance or '') else ''}>{lbl}</option>"
            for val, lbl in dist_choices
        )
        clear_btn = " <a href='/memory' class='sw-btn'>Clear</a>" if (q.strip() or agent_type or max_distance) else ""
        search_card = (
            f"<div class='sw-card'>"
            f"<form class='sw-fields' method='get' action='/memory'>"
            f"<input type='search' name='q' value='{_escape(q)}' "
            f"placeholder='Search verified findings, theorems, algorithms, or notation...' "
            f"style='flex:1; min-width:260px'{' autofocus' if not q.strip() else ''}>"
            f"<label>Agent:</label><select name='agent_type'><option value=''>all</option>{at_opts}</select>"
            f"<label>Top K:</label><select name='k'>{k_opts}</select>"
            f"<label>Max dist:</label><select name='max_distance'>{dist_opts}</select>"
            f"<button class='sw-btn sw-btn-primary'>Search</button>{clear_btn}"
            f"</form></div>"
        )

        results_html = ""
        if q.strip():
            hits, elapsed_ms, err = _run_memory_search(q, k=k, agent_type=agent_type, max_distance=max_distance)
            if err:
                results_html = (
                    f"<div class='sw-card' style='border-left:4px solid var(--bad)'>"
                    f"<h3 style='margin-top:0; color:var(--bad)'>Search error</h3>"
                    f"<p>{_escape(err)}</p></div>"
                )
            elif not hits:
                results_html = (
                    f"<div class='sw-card'><p class='sw-empty'>"
                    f"No matching chunks found for <b>{_escape(q)}</b> ({elapsed_ms:.0f} ms). "
                    f"Try relaxing <b>Max dist</b> to <code>All (&lt;= 2.00)</code> or clearing the agent filter."
                    f"</p></div>"
                )
            else:
                hit_cards: list[str] = []
                for idx, h in enumerate(hits, start=1):
                    tid = h.get("task_id")
                    title = h.get("title") or (f"Task #{tid}" if tid is not None else str(h.get("id") or "chunk"))
                    task_link = (
                        f"<a href='/task/{tid}' style='font-weight:600'>#{tid} {_escape(title)}</a>"
                        if tid is not None
                        else f"<b>{_escape(title)}</b>"
                    )
                    dist = h.get("distance")
                    if dist is not None:
                        sim_pct = max(0.0, min(100.0, (1.0 - float(dist)) * 100.0))
                        scls = "ok" if sim_pct >= 65 else ("diff-medium" if sim_pct >= 40 else "bad")
                        bar_cls = "ok" if sim_pct >= 65 else ("gold" if sim_pct >= 40 else "")
                        score_html = (
                            f"<div class='sw-hbar-wrap' style='min-width:190px'>"
                            f"<span class='pill {scls}'>{sim_pct:.0f}% match</span>"
                            f"<div class='sw-hbar'><div class='sw-hbar-fill {bar_cls}' style='width:{sim_pct:.1f}%'></div></div>"
                            f"<small class='dim' title='Cosine distance (lower is closer)'>d={float(dist):.3f}</small>"
                            f"</div>"
                        )
                    else:
                        score_html = ""
                    chunk_badge = f"<span class='pill state-queued'>chunk #{int(h.get('chunk_idx') or 0)}</span>"
                    excerpt = _highlight_terms(str(h.get("text") or ""), q)
                    hit_cards.append(
                        f"<div class='sw-card'>"
                        f"<div style='display:flex; justify-content:space-between; align-items:center; gap:.75rem; flex-wrap:wrap; margin-bottom:.65rem'>"
                        f"<div style='display:flex; align-items:center; gap:.5rem; flex-wrap:wrap'>"
                        f"<span class='dim'>#{idx}</span> {task_link} "
                        f"{_agent_chip(h.get('agent_type'))} {chunk_badge}</div>"
                        f"{score_html}</div>"
                        f"<pre class='result' style='margin:0; max-height:320px; overflow-y:auto'>{excerpt}</pre>"
                        f"</div>"
                    )
                results_html = (
                    f"<div style='display:flex; justify-content:space-between; align-items:center; margin-bottom:.6rem'>"
                    f"<small>Showing <b>{len(hits)}</b> hit(s) for <code>{_escape(q)}</code> in {elapsed_ms:.0f} ms</small>"
                    f"</div>{''.join(hit_cards)}"
                )
        else:
            recent = sorted(verified_tasks, key=lambda t: t.updated_at or "", reverse=True)[:15]
            recent_rows = "".join(
                f"<tr><td>{t.id}</td>"
                f"<td><a href='/task/{t.id}' style='font-weight:600'>{_escape(t.title)}</a></td>"
                f"<td>{_agent_chip(t.required_agent_type)}</td>"
                f"<td>{_diff_pill(t.difficulty)}</td>"
                f"<td>{_rel_time(t.updated_at or t.created_at)}</td>"
                f"<td><a class='sw-btn' href='/memory?q={quote_plus(t.title)}'>Find similar</a></td></tr>"
                for t in recent
            ) or _empty_row(6)
            results_html = (
                f"<div class='sw-card'><h3>Recently Verified Tasks in Memory</h3>"
                f"<div class='sw-table-wrap'><table><thead>"
                f"<tr><th>ID</th><th>Title</th><th>Agent</th><th>Difficulty</th><th>Verified</th><th>Action</th></tr>"
                f"</thead><tbody>{recent_rows}</tbody></table></div></div>"
            )

        return _base_html("memory") + (
            f"<div class='sw-card' style='display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:.75rem'>"
            f"<div><h1 style='margin:0'>Verified Memory Explorer</h1>"
            f"<p class='dim' style='margin:.2rem 0 0'>Search the ChromaDB semantic index used by agents via <code>search_context</code>. Only orchestrator-verified tasks are indexed.</p></div>"
            f"{tab_bar}</div>"
            f"{kpi_strip}"
            f"{search_card}"
            f"{results_html}"
        ) + _end_html(auto_refresh=False)

    @app.get("/run", response_class=HTMLResponse)
    def run(request: Request) -> str:
        rs = store.get_run()
        publish = "" if rs.status == "answered" else (
            "<form class='sw-form' method='post' action='/publish-report'><button class='sw-btn sw-btn-primary'>Publish report</button></form>"
        )
        end_run = "" if rs.status in ("answered", "ended", "budget_exhausted") else (
            " <form class='sw-form' method='post' action='/end' onsubmit=\"return confirm('End the current research run?')\">"
            "<button class='sw-btn sw-btn-danger'>End run</button></form>"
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
        steering_ctl = ""
        if rs.status in ("running", "answered"):
            pending_note = f" <span class='pill state-running'>+{rs.expand_request} queued for generation</span>" if rs.expand_request else ""
            await_note = " <span class='pill state-completed'>Awaiting Steering</span>" if rs.awaiting_steering else ""
            steering_ctl = (
                f"<div style='margin-top:.85rem; padding-top:.85rem; border-top:1px solid var(--border)'>"
                f"<form class='sw-fields' method='post' action='/expand-tasks'>"
                f"<input type='hidden' name='next' value='/run'>"
                f"<label><b>Orchestrator steering:</b> Generate</label>"
                f"<input type='number' name='count' value='5' min='1' max='50' style='width:72px'>"
                f"<button class='sw-btn sw-btn-primary'>Generate more tasks</button>"
                f"{await_note}{pending_note}</form></div>"
            )
        return _base_html("run") + (
            f"<div class='sw-card'><h1>Run {status}</h1>"
            f"<p><b>Question:</b> {_escape(rs.question or '-')}</p>"
            f"<p><b>Started:</b> {_rel_time(rs.started_at)}</p>"
            f"<p>{publish}{end_run}{report_ctl}{paper_ctl}</p>"
            f"{steering_ctl}</div>"
        ) + _end_html()

    @app.post("/expand-tasks")
    def expand_tasks(count: int = Form(5), next: str = Form("/run")) -> RedirectResponse:
        store.request_expansion(count)
        return RedirectResponse(_safe_next(next), status_code=303)

    @app.post("/publish-report")
    def publish_report() -> RedirectResponse:
        store.finalize_report()
        return RedirectResponse("/run", status_code=303)

    @app.get("/usage", response_class=HTMLResponse)
    def usage(request: Request) -> str:
        c = store.get_counters()
        tin = int(c.get("tokens_in", 0))
        tout = int(c.get("tokens_out", 0))
        tot_tokens = tin + tout
        cost = float(c.get("cost", 0.0)) or 0.0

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

        kpi_cards = (
            f"<div class='sw-kpi-grid'>"
            f"<div class='sw-card sw-kpi' style='margin:0'><div class='sw-stat-label'>Total tokens in</div><div class='sw-stat-value'>{tin:,}</div><small>prompt / input</small></div>"
            f"<div class='sw-card sw-kpi' style='margin:0'><div class='sw-stat-label'>Total tokens out</div><div class='sw-stat-value'>{tout:,}</div><small>completion / output</small></div>"
            f"<div class='sw-card sw-kpi kpi-ok' style='margin:0'><div class='sw-stat-label'>Total tokens</div><div class='sw-stat-value'>{tot_tokens:,}</div>"
            f"{_gauge(tot_tokens, max_tok, f'cap {max_tok:,}')}</div>"
            f"<div class='sw-card sw-kpi kpi-gold' style='margin:0'><div class='sw-stat-label'>Total cost</div><div class='sw-stat-value'>${cost:.4f}</div>"
            f"{_gauge(cost, max_money, f'cap ${max_money:.2f}')}</div>"
            f"</div>"
        )

        per = store.get_model_usage()
        sorted_models = sorted(per.items(), key=lambda kv: -kv[1].get("cost", 0))
        max_m_cost = max((float(d.get("cost", 0.0)) for d in per.values()), default=0.0) or 1.0
        palette = ["#38bdf8", "#e6b74c", "#4ade80", "#c084fc", "#f97316", "#f472b6", "#22d3ee"]
        model_slices = [
            (m, float(d.get("cost", 0.0)), palette[i % len(palette)], f"${float(d.get('cost', 0.0)):.4f}")
            for i, (m, d) in enumerate(sorted_models)
        ]
        model_chart = (
            f"<div class='sw-card'><h3>Cost Share by Model</h3>"
            f"{_svg_donut(model_slices, f'${cost:.4f}', f'{len(sorted_models)} models')}</div>"
            if any(v > 0 for _, v, _, _ in model_slices)
            else ""
        )
        model_rows = "".join(
            f"<tr><td><b>{_escape(m)}</b></td><td>{int(d.get('tokens_in', 0)):,}</td><td>{int(d.get('tokens_out', 0)):,}</td>"
            f"<td><div class='sw-hbar-wrap'><span>${float(d.get('cost', 0)):.4f}</span>"
            f"<div class='sw-hbar'><div class='sw-hbar-fill gold' style='width:{min(100.0, 100.0 * float(d.get('cost', 0)) / max_m_cost):.1f}%'></div></div></div></td></tr>"
            for m, d in sorted_models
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
        max_t_cost = max((float(u.get("cost", 0.0)) for u in by_task_rows), default=0.0) or 1.0
        task_rows = "".join(
            f"<tr><td><a href='/task/{u['task_id']}'>#{u['task_id']} {_escape(_task_title(u['task_id']))}</a></td>"
            f"<td>{int(u['tokens_in']):,}</td><td>{int(u['tokens_out']):,}</td>"
            f"<td><div class='sw-hbar-wrap'><span>${float(u['cost']):.4f}</span>"
            f"<div class='sw-hbar'><div class='sw-hbar-fill' style='width:{min(100.0, 100.0 * float(u['cost']) / max_t_cost):.1f}%'></div></div></div></td></tr>"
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
            f"<div class='sw-card'><h1>Usage</h1><p class='dim'>Token consumption, budget caps, and spend breakdown by model and task.</p></div>"
            f"{kpi_cards}"
            f"{model_chart}"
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

        max_type_cost = max((d["cost"] for d in by_type.values()), default=0.0) or 1.0
        type_rows = "".join(
            f"<tr><td>{_agent_chip(at) if at != '(unassigned)' else _escape(at)}</td><td>{d['total']}</td><td>{d['verified']}</td><td>{d['failed']}</td>"
            f"<td><div class='sw-hbar-wrap'><span>{(100.0 * d['first_pass'] / d['verified']):.0f}%</span>"
            f"<div class='sw-hbar'><div class='sw-hbar-fill ok' style='width:{100.0 * d['first_pass'] / d['verified']:.1f}%'></div></div></div></td>"
            f"<td>{(d['requeues'] / d['total']):.2f}</td>"
            f"<td><div class='sw-hbar-wrap'><span>${d['cost']:.4f}</span>"
            f"<div class='sw-hbar'><div class='sw-hbar-fill gold' style='width:{min(100.0, 100.0 * d['cost'] / max_type_cost):.1f}%'></div></div></div></td></tr>"
            if d["verified"]
            else f"<tr><td>{_agent_chip(at) if at != '(unassigned)' else _escape(at)}</td><td>{d['total']}</td><td>{d['verified']}</td><td>{d['failed']}</td>"
            f"<td>-</td><td>{(d['requeues'] / d['total']):.2f}</td>"
            f"<td><div class='sw-hbar-wrap'><span>${d['cost']:.4f}</span>"
            f"<div class='sw-hbar'><div class='sw-hbar-fill gold' style='width:{min(100.0, 100.0 * d['cost'] / max_type_cost):.1f}%'></div></div></div></td></tr>"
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
                    f"<td>{_agent_chip(rt.required_agent_type)}</td><td>{_diff_pill(rt.difficulty)}</td>"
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
            f"<tr><td>{_rel_time(it.get('ts'))}</td>"
            f"<td><a href='/task/{it['task_id']}'>#{it['task_id']} {_escape((it.get('title') or '')[:45])}</a></td>"
            f"<td>{_pill(str(it.get('kind') or ''))}</td>"
            f"<td>{_escape((it.get('note') or '')[:180])}</td></tr>"
            for it in issues
        ) or _empty_row(4)

        state_palette = [
            ("Verified", sum(1 for t in all_tasks if t.state == "verified"), "#16a34a"),
            ("Running", sum(1 for t in all_tasks if t.state == "running"), "#0ea5e9"),
            ("Awaiting verify", sum(1 for t in all_tasks if t.state == "completed"), "#eab308"),
            ("Queued", sum(1 for t in all_tasks if t.state == "queued"), "#94a3b8"),
            ("Failed", sum(1 for t in all_tasks if t.state == "failed"), "#dc2626"),
            ("Proposed", sum(1 for t in all_tasks if t.state == "proposed"), "#818cf8"),
        ]
        state_slices = [(lbl, float(cnt), col, str(cnt)) for lbl, cnt, col in state_palette if cnt > 0]
        type_colors = {
            "research": "#38bdf8", "planner": "#c084fc", "code": "#34d399",
            "reviewer": "#fbbf24", "extraction": "#22d3ee", "editor": "#f472b6", "synthesis": "#818cf8",
        }
        fallback_pal = ["#38bdf8", "#e6b74c", "#4ade80", "#c084fc", "#f97316", "#f472b6", "#22d3ee"]
        tot_type_cost = sum(d["cost"] for d in by_type.values())
        if tot_type_cost > 0:
            agent_slices = [
                (
                    at,
                    d["cost"],
                    type_colors.get(at.lower(), fallback_pal[i % len(fallback_pal)]),
                    f"${d['cost']:.4f}",
                )
                for i, (at, d) in enumerate(sorted(by_type.items(), key=lambda kv: -kv[1]["cost"]))
                if d["cost"] > 0
            ]
            agent_chart_title = "Cost by Agent Type"
            agent_center = (f"${tot_type_cost:.4f}", "attributed")
        else:
            agent_slices = [
                (
                    at,
                    float(d["total"]),
                    type_colors.get(at.lower(), fallback_pal[i % len(fallback_pal)]),
                    f"{d['total']} tasks",
                )
                for i, (at, d) in enumerate(sorted(by_type.items(), key=lambda kv: -kv[1]["total"]))
                if d["total"] > 0
            ]
            agent_chart_title = "Tasks by Agent Type"
            agent_center = (str(total_tasks), "tasks")
        charts_row = (
            f"<div class='sw-chart-grid'>"
            f"<div class='sw-card' style='margin:0'><h3>Task State Distribution</h3>"
            f"{_svg_donut(state_slices, str(total_tasks), 'total tasks')}</div>"
            f"<div class='sw-card' style='margin:0'><h3>{agent_chart_title}</h3>"
            f"{_svg_donut(agent_slices, agent_center[0], agent_center[1])}</div>"
            f"</div>"
        )

        tot_active_diff = max(1, sum(v["total"] for v in by_diff.values()))
        e_pct = 100.0 * by_diff["easy"]["total"] / tot_active_diff
        m_pct = 100.0 * by_diff["medium"]["total"] / tot_active_diff
        h_pct = 100.0 * by_diff["hard"]["total"] / tot_active_diff
        diff_bar_card = (
            f"<div class='sw-card'><h3>Difficulty Mix (Actual vs Target)</h3>"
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
            f"<div class='sw-kpi-grid'>"
            f"<div class='sw-card sw-kpi kpi-ok' style='margin:0'><div class='sw-stat-label'>Verification pass rate</div><div class='sw-stat-value ok'>{pass_rate:.1f}%</div><small>{len(verified_tasks)}/{judged} terminal judged</small></div>"
            f"<div class='sw-card sw-kpi kpi-ok' style='margin:0'><div class='sw-stat-label'>First-pass verified</div><div class='sw-stat-value ok'>{first_pass_rate:.1f}%</div><small>{len(first_pass)}/{len(verified_tasks)} zero-requeue</small></div>"
            f"<div class='sw-card sw-kpi' style='margin:0'><div class='sw-stat-label'>Throughput &amp; Avg Duration</div><div class='sw-stat-value'>{verified_per_hr:.1f}/hr</div><small>avg {avg_dur_label} / task</small></div>"
            f"<div class='sw-card sw-kpi kpi-gold' style='margin:0'><div class='sw-stat-label'>Cost / verified task</div><div class='sw-stat-value'>${cost_per_verified:.4f}</div><small>avg {avg_requeues:.2f} requeues/task</small></div>"
            f"<div class='sw-card sw-kpi kpi-bad' style='margin:0'><div class='sw-stat-label'>Productive vs Failed spend</div><div class='sw-stat-value'>${productive_cost:.4f}</div><small class='bad'>${wasted_cost:.4f} on failed tasks</small></div>"
            f"</div>"
        )
        return _base_html("analytics") + (
            f"<div class='sw-card'><h1>Run Analytics</h1><p class='dim'>Verification efficiency, throughput, retry rates, and cost attribution across agent types and difficulties.</p></div>"
            f"{summary_cards}"
            f"{charts_row}"
            f"{diff_bar_card}"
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
        report_html = f"<article class='sw-prose'>{_render_md(rs.final_report)}</article>" if rs.final_report else body
        return _base_html("report") + (
            f"<div class='sw-card'><div style='display:flex; justify-content:space-between; align-items:center; margin-bottom:.75rem; flex-wrap:wrap; gap:.5rem'>"
            f"<h1>Final Report</h1><div style='display:flex; gap:.5rem; align-items:center'>{paper_btn}{download_btn}</div></div>"
            f"{report_html}</div>"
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
            for p in (Path("report.md"), Path(artefacts_path) / "report.md"):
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
                    "paper_html": _render_md(rs.final_paper or ""),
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

    def _safe_next(target: str) -> str:
        t = (target or "").strip()
        return t if (t.startswith("/") and not t.startswith("//")) else "/"

    @app.post("/set-priority")
    def set_priority(id: int = Form(...), priority: int = Form(0), next: str = Form("/")) -> RedirectResponse:
        store.set_priority(id, priority)
        return RedirectResponse(_safe_next(next), status_code=303)

    @app.post("/edit-desc")
    def edit_desc(id: int = Form(...), description: str = Form(...), next: str = Form("/")) -> RedirectResponse:
        store.set_description(id, description)
        return RedirectResponse(_safe_next(next), status_code=303)

    @app.post("/set-state")
    def set_state(id: int = Form(...), state: str = Form(...)):
        store.transition(id, state)
        return RedirectResponse("/", status_code=303)

    @app.post("/requeue")
    def requeue(id: int = Form(...), next: str = Form("/")) -> RedirectResponse:
        t = store.get_task(id)
        if t and t.state in ("completed", "failed", "verified", "removed"):
            cid = store.forget_embedding(id)
            if cid and vectors is not None:
                vectors.delete(cid, task_id=id)
            store.delete_kg_for_task(id)
            store.set_result(id, "")
            store.transition(id, "queued", actor="dashboard", detail="requeued from dashboard")
        return RedirectResponse(_safe_next(next), status_code=303)

    @app.post("/add-task")
    def add_task(title: str = Form(...), description: str = Form(...), agent_type: str = Form(""), priority: int = Form(0), difficulty: str = Form("medium")) -> RedirectResponse:
        store.add_task(title, description, agent_type or None, priority, "proposed", "dashboard", difficulty=difficulty)
        return RedirectResponse("/", status_code=303)

    @app.post("/run/start")
    def run_start(next: str = Form("/")) -> RedirectResponse:
        store.resume_or_start_run()
        target = next if next.startswith("/") else "/"
        return RedirectResponse(target, status_code=303)

    @app.post("/run/pause")
    def run_pause(next: str = Form("/")) -> RedirectResponse:
        store.pause_run()
        target = next if next.startswith("/") else "/"
        return RedirectResponse(target, status_code=303)

    @app.post("/run/stop")
    def run_stop(next: str = Form("/")) -> RedirectResponse:
        rs = store.get_run()
        if rs.status in ("running", "paused"):
            rs.status = "ended"
            store.set_run(rs)
        target = next if next.startswith("/") else "/"
        return RedirectResponse(target, status_code=303)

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
            f"<td title='{int(a['size'] or 0):,} B'>{_fmt_bytes(a['size'])}</td><td>{_escape(a['kind'] or 'text')}</td>"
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
            f"<h2>Artefact: {_escape(a['name'])} <small title='{int(a['size'] or 0):,} B'>({_fmt_bytes(a['size'])}, {_escape(a['kind'] or 'text')})</small></h2>"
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