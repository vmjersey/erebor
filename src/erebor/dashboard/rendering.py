"""Pure HTML/Markdown/SVG rendering, formatting, and HTTP response helpers for the dashboard."""
from __future__ import annotations

from datetime import datetime, timezone
import html
import json
import math
import re
from typing import Any

from fastapi.responses import Response

NAV = [
    ("/", "Queue", "queue"),
    ("/dag", "DAG", "dag"),
    ("/agents", "Agents", "agents"),
    ("/orchestrator", "Orchestrator", "orchestrator"),
    ("/memory", "Memory", "memory"),
    ("/paper", "Paper", "report"),
    ("/analytics", "Analytics", "analytics"),
]

STATE_COLORS: dict[str, str] = {
    "verified": "#16a34a",
    "running": "#0ea5e9",
    "completed": "#eab308",
    "queued": "#64748b",
    "proposed": "#6366f1",
    "failed": "#dc2626",
    "removed": "#94a3b8",
}

AGENT_TYPE_COLORS: dict[str, str] = {
    "research": "#38bdf8",
    "planner": "#a855f7",
    "code": "#10b981",
    "reviewer": "#f59e0b",
    "extraction": "#06b6d4",
    "editor": "#ec4899",
    "synthesis": "#6366f1",
    "orchestrator": "#d97706",
    "daemon": "#14b8a6",
    "kg": "#8b5cf6",
}

KG_KIND_COLORS: dict[str, str] = {
    "Symbol": "#38bdf8",
    "Theorem": "#a855f7",
    "Assumption": "#f59e0b",
    "Algorithm": "#10b981",
    "Experiment": "#ec4899",
    "Citation": "#6366f1",
    "Concept": "#06b6d4",
}

_SEMANTIC_STATES = frozenset({
    "verified", "running", "completed", "queued", "proposed",
    "failed", "removed", "blocked", "working", "idle", "active", "stuck",
    "answered", "ended", "budget_exhausted",
})

_AGENT_CHIP_TYPES = frozenset(AGENT_TYPE_COLORS.keys())
DIFF_ORDER = {"easy": 0, "medium": 1, "hard": 2}


def _escape(s: str | None) -> str:
    return html.escape(s or "")


def _safe_next(target: str) -> str:
    t = (target or "").strip()
    return t if (t.startswith("/") and not t.startswith("//")) else "/"


def _no_store_json(payload: Any) -> Response:
    return Response(
        json.dumps(payload),
        media_type="application/json",
        headers={"Cache-Control": "no-store"},
    )


def _markdown_download(content: str, filename: str) -> Response:
    return Response(
        content=content,
        media_type="text/markdown; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


def _fmt_dur(secs: float | None) -> str:
    if secs is None:
        return "-"
    s = max(0, int(secs))
    if s < 60:
        return f"{s}s"
    if s < 3600:
        return f"{s // 60}m {s % 60}s"
    return f"{s // 3600}h {(s % 3600) // 60}m"


def _render_md(text: str) -> str:
    """XSS-safe Markdown-to-HTML renderer with GFM tables, math protection, lists, and code blocks."""
    src = text or ""
    if not src.strip():
        return ""
    lines = src.splitlines()
    out: list[str] = []
    in_code = False
    code_buf: list[str] = []
    in_math_delim: str | None = None
    math_buf: list[str] = []
    list_tag: str | None = None  # "ul" | "ol"
    in_quote = False

    def _close_blocks() -> None:
        nonlocal list_tag, in_quote
        if list_tag:
            out.append(f"</{list_tag}>")
            list_tag = None
        if in_quote:
            out.append("</blockquote>")
            in_quote = False

    def _inline(s: str) -> str:
        # Protect inline code and LaTeX math spans so `*` / `_` inside them are never turned into <em>/<strong>.
        tokens: list[str] = []

        def _stash(rendered: str) -> str:
            idx = len(tokens)
            tokens.append(rendered)
            return f"\x00TOK{idx}\x00"

        # 1. Inline code spans
        s = re.sub(r"`([^`]+)`", lambda m: _stash(f"<code>{html.escape(m.group(1))}</code>"), s)
        # 2. Inline/display LaTeX spans: $$...$$, \[...\], \(...\), $...$
        s = re.sub(
            r"\$\$(.+?)\$\$",
            lambda m: _stash(f"<span class='sw-math-inline'>$$" + html.escape(m.group(1)) + "$$</span>"),
            s,
        )
        s = re.sub(
            r"\\\[(.+?)\\\]",
            lambda m: _stash(f"<span class='sw-math-inline'>\\[" + html.escape(m.group(1)) + "\\]</span>"),
            s,
        )
        s = re.sub(
            r"\\\((.+?)\\\)",
            lambda m: _stash(f"<span class='sw-math-inline'>\\(" + html.escape(m.group(1)) + "\\)</span>"),
            s,
        )
        s = re.sub(
            r"(?<!\$)\$(?!\$)(?!\s)([^$\n]+?)(?<!\s)\$(?!\$)",
            lambda m: _stash(f"<span class='sw-math-inline'>$" + html.escape(m.group(1)) + "$</span>"),
            s,
        )
        # 3. Escape remaining HTML
        s = html.escape(s)
        # 4. Safe Markdown links [label](https://...)
        s = re.sub(
            r"\[([^\]]+)\]\((https?://[^)\s]+)\)",
            r"<a href='\2' target='_blank' rel='noopener noreferrer'>\1</a>",
            s,
        )
        # 5. Bold and italic
        s = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", s)
        s = re.sub(r"(?<!\*)\*([^*\n]+)\*(?!\*)", r"<em>\1</em>", s)
        # 6. Restore stashed code/math spans
        for idx, tok in enumerate(tokens):
            s = s.replace(f"\x00TOK{idx}\x00", tok)
        return s

    def _split_table_row(line: str) -> list[str]:
        s = line.strip()
        if s.startswith("|"):
            s = s[1:]
        if s.endswith("|"):
            s = s[:-1]
        # Split on unescaped pipes
        return [c.strip().replace("\\|", "|") for c in re.split(r"(?<!\\)\|", s)]

    def _is_table_sep(line: str) -> bool:
        s = line.strip()
        if "|" not in s:
            return False
        cells = _split_table_row(s)
        return bool(cells) and all(bool(re.match(r"^:?-{2,}:?$", c)) for c in cells)

    def _table_aligns(line: str) -> list[str]:
        aligns: list[str] = []
        for c in _split_table_row(line):
            left = c.startswith(":")
            right = c.endswith(":")
            if left and right:
                aligns.append("center")
            elif right:
                aligns.append("right")
            else:
                aligns.append("left")
        return aligns

    i = 0
    n = len(lines)
    while i < n:
        raw = lines[i]
        s = raw.strip()

        # Fenced code blocks
        if s.startswith("```") and in_math_delim is None:
            _close_blocks()
            if in_code:
                out.append("<pre class='result'>" + html.escape("\n".join(code_buf)) + "</pre>")
                code_buf = []
                in_code = False
            else:
                in_code = True
            i += 1
            continue
        if in_code:
            code_buf.append(raw)
            i += 1
            continue

        # Multi-line display math blocks ($$...$$ or \[...\])
        if in_math_delim is not None:
            end_tok = "$$" if in_math_delim == "$$" else "\\]"
            if s.endswith(end_tok):
                tail = s[: -len(end_tok)].strip()
                if tail:
                    math_buf.append(tail)
                body = "\n".join(math_buf)
                out.append(f"<div class='sw-math-block'>{in_math_delim}\n{html.escape(body)}\n{end_tok}</div>")
                math_buf = []
                in_math_delim = None
            else:
                math_buf.append(raw)
            i += 1
            continue

        if s == "$$" or (s.startswith("$$") and not s[2:].rstrip().endswith("$$")):
            _close_blocks()
            in_math_delim = "$$"
            rest = s[2:].strip()
            math_buf = [rest] if rest else []
            i += 1
            continue
        if s.startswith("$$") and s.endswith("$$") and len(s) > 4:
            _close_blocks()
            out.append(f"<div class='sw-math-block'>{html.escape(s)}</div>")
            i += 1
            continue
        if s == "\\[" or (s.startswith("\\[") and not s[2:].rstrip().endswith("\\]")):
            _close_blocks()
            in_math_delim = "\\["
            rest = s[2:].strip()
            math_buf = [rest] if rest else []
            i += 1
            continue
        if s.startswith("\\[") and s.endswith("\\]") and len(s) > 4:
            _close_blocks()
            out.append(f"<div class='sw-math-block'>{html.escape(s)}</div>")
            i += 1
            continue

        if not s:
            _close_blocks()
            i += 1
            continue

        # Horizontal rule
        if re.match(r"^(?:-{3,}|\*{3,}|_{3,})$", s):
            _close_blocks()
            out.append("<hr class='sw-prose-hr'>")
            i += 1
            continue

        # Headings (# through ####)
        m_h = re.match(r"^(#{1,4})\s+(.*)$", s)
        if m_h:
            _close_blocks()
            lvl = min(4, len(m_h.group(1)))
            out.append(f"<h{lvl}>{_inline(m_h.group(2))}</h{lvl}>")
            i += 1
            continue

        # GFM Pipe Tables
        if "|" in s and (i + 1) < n and _is_table_sep(lines[i + 1]):
            _close_blocks()
            headers = _split_table_row(s)
            aligns = _table_aligns(lines[i + 1])
            i += 2
            body_rows: list[list[str]] = []
            while i < n:
                row_s = lines[i].strip()
                if not row_s or "|" not in row_s or row_s.startswith("#") or row_s.startswith("```"):
                    break
                body_rows.append(_split_table_row(row_s))
                i += 1
            th_html = "".join(
                f"<th style='text-align:{aligns[c] if c < len(aligns) else 'left'}'>{_inline(h)}</th>"
                for c, h in enumerate(headers)
            )
            tr_html: list[str] = []
            for row in body_rows:
                tds = "".join(
                    f"<td style='text-align:{aligns[c] if c < len(aligns) else 'left'}'>{_inline(cell)}</td>"
                    for c, cell in enumerate(row)
                )
                tr_html.append(f"<tr>{tds}</tr>")
            out.append(
                "<div class='sw-table-wrap sw-prose-table'><table>"
                f"<thead><tr>{th_html}</tr></thead>"
                f"<tbody>{''.join(tr_html)}</tbody></table></div>"
            )
            continue

        # Blockquotes
        if s.startswith("> "):
            if list_tag:
                out.append(f"</{list_tag}>")
                list_tag = None
            if not in_quote:
                out.append("<blockquote>")
                in_quote = True
            out.append(f"<p>{_inline(s[2:])}</p>")
            i += 1
            continue
        elif in_quote:
            out.append("</blockquote>")
            in_quote = False

        # Unordered list
        if s.startswith(("- ", "* ")):
            if list_tag and list_tag != "ul":
                out.append(f"</{list_tag}>")
                list_tag = None
            if not list_tag:
                out.append("<ul>")
                list_tag = "ul"
            out.append(f"<li>{_inline(s[2:])}</li>")
            i += 1
            continue

        # Ordered list
        m_ol = re.match(r"^\d+\.\s+(.*)$", s)
        if m_ol:
            if list_tag and list_tag != "ol":
                out.append(f"</{list_tag}>")
                list_tag = None
            if not list_tag:
                out.append("<ol>")
                list_tag = "ol"
            out.append(f"<li>{_inline(m_ol.group(1))}</li>")
            i += 1
            continue

        _close_blocks()
        out.append(f"<p>{_inline(s)}</p>")
        i += 1

    if in_code and code_buf:
        out.append("<pre class='result'>" + html.escape("\n".join(code_buf)) + "</pre>")
    if in_math_delim is not None and math_buf:
        end_tok = "$$" if in_math_delim == "$$" else "\\]"
        out.append(f"<div class='sw-math-block'>{in_math_delim}\n{html.escape(chr(10).join(math_buf))}\n{end_tok}</div>")
    _close_blocks()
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
    """Render a zero-dependency inline SVG donut chart with an adjacent legend."""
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


def _agent_chip(agent_type: str | None) -> str:
    at = (agent_type or "").strip()
    if not at:
        return "<span class='dim'>-</span>"
    cls = f"chip-{at.lower()}" if at.lower() in _AGENT_CHIP_TYPES else ""
    return f"<span class='chip {cls}'>{_escape(at)}</span>"


def _empty_row(span: int) -> str:
    return f"<tr><td colspan='{span}' class='sw-empty'>Nothing here yet</td></tr>"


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
        padding:.75rem .75rem; position:sticky; top:0; z-index:20;
      }}
      .sw-header-inner{{width:100%; margin:0 auto; display:flex; align-items:center; gap:1rem; flex-wrap:wrap}}
      .sw-brand{{font-weight:700; font-size:1.05rem; color:var(--ink); display:flex; align-items:center; gap:.55rem; margin-right:.5rem}}
      .sw-brand svg{{flex:none}}
      .sw-nav-wrap{{display:flex; gap:.25rem; flex-wrap:wrap; align-items:center}}
      .sw-nav{{padding:.38rem .85rem; border-radius:999px; color:var(--muted); font-size:.88rem; font-weight:500; transition:all .15s ease}}
      .sw-nav:hover{{text-decoration:none; color:var(--ink); background:var(--surface-2)}}
      .sw-nav[data-active="on"]{{background:var(--accent); color:#0b111b; font-weight:600}}
      html:not([data-theme="dark"]) .sw-nav[data-active="on"]{{color:#fff}}
      .sw-header-controls{{margin-left:auto; display:flex; align-items:center; gap:.5rem}}
      .sw-main{{width:100%; margin:0; padding:1.15rem .75rem 2.5rem}}
      .sw-card{{
        background:var(--surface); border:1px solid var(--border); border-radius:var(--radius);
        padding:1.15rem 1.35rem; margin-bottom:1.15rem; box-shadow:var(--shadow);
      }}
      .sw-kpi{{border-top:3px solid var(--accent); position:relative}}
      .sw-kpi.kpi-ok{{border-top-color:var(--ok)}}
      .sw-kpi.kpi-gold{{border-top-color:var(--gold)}}
      .sw-kpi.kpi-bad{{border-top-color:var(--bad)}}
      .sw-kpi[data-tooltip], .sw-card-head[data-tooltip], .sw-chart-card[data-tooltip]{{cursor:help; position:relative}}
      .sw-kpi[data-tooltip]::before{{
        content:"?"; position:absolute; top:.6rem; right:.7rem;
        width:16px; height:16px; border-radius:999px; border:1px solid var(--border);
        background:var(--surface-2); color:var(--muted); font-size:.68rem; font-weight:700;
        display:flex; align-items:center; justify-content:center; line-height:1; opacity:.75;
      }}
      .sw-kpi[data-tooltip]:hover::before{{opacity:1; border-color:var(--accent); color:var(--accent)}}
      .sw-card-head{{display:flex; align-items:center; gap:.45rem; margin-bottom:.5rem}}
      .sw-card-head h3{{margin:0}}
      .sw-help{{
        display:inline-flex; align-items:center; justify-content:center;
        width:17px; height:17px; border-radius:999px; border:1px solid var(--border);
        background:var(--surface-2); color:var(--muted); font-size:.7rem; font-weight:700;
        line-height:1; flex:none; opacity:.8; transition:all .15s ease;
      }}
      .sw-card-head:hover .sw-help, .sw-help:focus{{opacity:1; border-color:var(--accent); color:var(--accent); outline:none}}
      .sw-kpi[data-tooltip]::after, .sw-card-head[data-tooltip]::after, .sw-chart-card[data-tooltip]::after{{
        content:attr(data-tooltip);
        position:absolute; left:0; top:calc(100% + 8px);
        width:min(340px, 85vw); padding:.6rem .8rem; border-radius:8px;
        background:#0f172a; color:#f8fafc; font-size:.76rem; font-weight:400; line-height:1.45;
        box-shadow:0 8px 24px rgba(0,0,0,.32); border:1px solid #334155;
        opacity:0; visibility:hidden; pointer-events:none;
        transition:opacity .15s ease, visibility .15s ease; z-index:40; white-space:normal; text-align:left;
      }}
      .sw-kpi-grid > .sw-kpi[data-tooltip]:not(:first-child):not(:last-child)::after{{left:50%; transform:translateX(-50%)}}
      .sw-kpi-grid > .sw-kpi[data-tooltip]:last-child::after{{left:auto; right:0}}
      .sw-chart-card[data-tooltip]::after{{top:2.85rem; left:1.15rem}}
      .sw-kpi[data-tooltip]:hover, .sw-card-head[data-tooltip]:hover, .sw-chart-card[data-tooltip]:hover{{z-index:25}}
      .sw-kpi[data-tooltip]:hover::after, .sw-card-head[data-tooltip]:hover::after, .sw-card-head[data-tooltip]:focus-within::after, .sw-chart-card[data-tooltip]:hover::after{{opacity:1; visibility:visible}}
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
      .chip-synthesis{{border-color:#6366f1; color:#4338ca}} .chip-orchestrator{{border-color:#d97706; color:#b45309}} .chip-daemon{{border-color:#14b8a6; color:#0f766e}} .chip-kg{{border-color:#8b5cf6; color:#6d28d9}}
      html[data-theme="dark"] .chip-research{{color:#38bdf8}} html[data-theme="dark"] .chip-planner{{color:#c084fc}}
      html[data-theme="dark"] .chip-code{{color:#34d399}} html[data-theme="dark"] .chip-reviewer{{color:#fbbf24}}
      html[data-theme="dark"] .chip-extraction{{color:#22d3ee}} html[data-theme="dark"] .chip-editor{{color:#f472b6}}
      html[data-theme="dark"] .chip-synthesis{{color:#818cf8}} html[data-theme="dark"] .chip-orchestrator{{color:#fbbf24}} html[data-theme="dark"] .chip-daemon{{color:#2dd4bf}} html[data-theme="dark"] .chip-kg{{color:#c4b5fd}}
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
      .sw-layout{{display:flex; gap:1rem; align-items:flex-start; width:100%}}
      .sw-sidebar{{flex:0 0 210px; position:sticky; top:72px}}
      .sw-sidebar-right{{flex:0 0 195px; position:sticky; top:72px}}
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
      .sw-prose{{max-width:980px; margin:0 auto; line-height:1.75; font-size:15.5px}}
      .sw-prose h1{{font-size:1.7rem; border-bottom:1px solid var(--border); padding-bottom:.45rem; margin:1.2rem 0 .85rem}}
      .sw-prose h2{{font-size:1.32rem; margin:1.65rem 0 .65rem; border-bottom:1px solid var(--border); padding-bottom:.25rem}}
      .sw-prose h3{{font-size:1.1rem; margin:1.2rem 0 .45rem; color:var(--ink)}}
      .sw-prose h4{{font-size:.98rem; margin:1rem 0 .35rem; color:var(--muted)}}
      .sw-prose code{{background:var(--code-bg); padding:.1rem .35rem; border-radius:4px; font-size:.86em}}
      .sw-prose ul,.sw-prose ol{{padding-left:1.5rem; margin:.5rem 0}} .sw-prose li{{margin:.28rem 0}}
      .sw-prose blockquote{{margin:.85rem 0; padding:.55rem 1rem; border-left:3px solid var(--accent); background:var(--surface-2); border-radius:0 8px 8px 0; color:var(--muted)}}
      .sw-prose-hr{{border:none; border-top:1px solid var(--border); margin:1.4rem 0}}
      .sw-prose-table{{margin:1rem 0; overflow-x:auto}}
      .sw-prose-table table{{font-size:.86rem; font-variant-numeric:tabular-nums}}
      .sw-prose-table th{{position:static; white-space:nowrap; font-size:.78rem; text-transform:none; letter-spacing:0; color:var(--ink)}}
      .sw-prose-table tbody tr:nth-child(even) td{{background:var(--surface-2)}}
      .sw-math-block{{margin:.95rem 0; padding:.65rem .9rem; overflow-x:auto; text-align:center; background:var(--surface-2); border:1px solid var(--border); border-radius:8px; font-size:1.02rem}}
      .sw-math-block .katex-display{{margin:0}}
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
