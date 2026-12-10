"""Verified Memory Explorer (Semantic Search & Knowledge Graph) routes and JSON APIs."""
from __future__ import annotations

import json
import time
from typing import Any
from urllib.parse import quote_plus

from fastapi import APIRouter
from fastapi.responses import HTMLResponse, Response

from ...store.kg import KG_NODE_KINDS, KG_RELATIONS
from ..context import DashboardContext
from ..rendering import (
    _agent_chip,
    _base_html,
    _diff_pill,
    _empty_row,
    _end_html,
    _escape,
    _highlight_terms,
    _no_store_json,
    _rel_time,
)

_KG_CANVAS_COLORS: dict[str, str] = {
    "Symbol": "#38bdf8",
    "Theorem": "#c084fc",
    "Algorithm": "#34d399",
    "Assumption": "#fbbf24",
    "Experiment": "#22d3ee",
    "Citation": "#818cf8",
}

_KIND_PILL_CLS: dict[str, str] = {
    "Symbol": "chip-research",
    "Theorem": "chip-planner",
    "Algorithm": "chip-code",
    "Assumption": "chip-reviewer",
    "Experiment": "chip-extraction",
    "Citation": "chip-synthesis",
}


def build_memory_router(ctx: DashboardContext) -> APIRouter:
    router = APIRouter()
    store = ctx.store
    vectors = ctx.vectors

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
            return hits, (time.perf_counter() - t0) * 1000.0, None
        except Exception as exc:  # noqa: BLE001
            return [], (time.perf_counter() - t0) * 1000.0, f"{type(exc).__name__}: {exc}"

    @router.get("/memory/api")
    def memory_api(q: str = "", k: int = 10, agent_type: str = "", max_distance: str = "") -> Response:
        hits, elapsed_ms, err = _run_memory_search(q, k=k, agent_type=agent_type, max_distance=max_distance)
        chunk_count = vectors.count() if vectors is not None else 0
        return _no_store_json(
            {
                "ok": err is None,
                "query": q,
                "indexed_chunks": chunk_count,
                "count": len(hits),
                "elapsed_ms": round(elapsed_ms, 1),
                "hits": hits,
                "error": err,
            }
        )

    @router.get("/memory/kg/api")
    def memory_kg_api(
        q: str = "",
        kind: str = "",
        src_kind: str = "",
        relation: str = "",
        dst_kind: str = "",
        limit: int = 30,
    ) -> Response:
        return _no_store_json(
            store.query_kg(
                query=q,
                kind=kind,
                src_kind=src_kind,
                relation=relation,
                dst_kind=dst_kind,
                limit=limit,
            )
        )

    @router.get("/memory/kg/graph")
    def memory_kg_graph(
        q: str = "",
        kind: str = "",
        src_kind: str = "",
        relation: str = "",
        dst_kind: str = "",
        limit: int = 140,
    ) -> Response:
        return _no_store_json(
            store.get_kg_graph(
                query=q,
                kind=kind,
                src_kind=src_kind,
                relation=relation,
                dst_kind=dst_kind,
                limit=limit,
            )
        )

    def _render_kg_tab(
        q: str,
        kind: str,
        kg_st: dict[str, Any],
        tab_bar: str,
        *,
        src_kind: str = "",
        relation: str = "",
        dst_kind: str = "",
    ) -> str:
        kg_res = store.query_kg(
            query=q,
            kind=kind,
            src_kind=src_kind,
            relation=relation,
            dst_kind=dst_kind,
            limit=50,
        )
        by_kind = kg_st.get("by_kind") or {}
        by_rel = kg_st.get("by_relation") or {}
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
        src_kind_opts = "".join(
            f"<option value='{k_name}'{' selected' if k_name.lower() == (src_kind or '').lower() else ''}>{k_name} ({by_kind.get(k_name, 0)})</option>"
            for k_name in KG_NODE_KINDS
        )
        dst_kind_opts = "".join(
            f"<option value='{k_name}'{' selected' if k_name.lower() == (dst_kind or '').lower() else ''}>{k_name} ({by_kind.get(k_name, 0)})</option>"
            for k_name in KG_NODE_KINDS
        )
        rel_opts = "".join(
            f"<option value='{r_name}'{' selected' if r_name.upper() == (relation or '').upper() else ''}>{r_name} ({by_rel.get(r_name, 0)})</option>"
            for r_name in KG_RELATIONS
        )
        has_kg_filter = any((q.strip(), kind, src_kind, relation, dst_kind))
        clear_kg = " <a href='/memory?tab=graph' class='sw-btn'>Clear</a>" if has_kg_filter else ""
        kg_search = (
            f"<div class='sw-card'><form class='sw-fields' method='get' action='/memory'>"
            f"<input type='hidden' name='tab' value='graph'>"
            f"<input type='search' name='q' value='{_escape(q)}' placeholder='Filter entities by symbol, theorem, algorithm, or summary...' style='flex:1; min-width:220px'>"
            f"<select name='src_kind' aria-label='Source entity type' title='Source entity type (arrow tail)'>"
            f"<option value=''>From: Any entity</option>{src_kind_opts}</select>"
            f"<span class='dim' style='font-weight:700; user-select:none'>&mdash;</span>"
            f"<select name='relation' aria-label='Relationship type' title='Relationship type'>"
            f"<option value=''>Relation: Any ({kg_st['edges']})</option>{rel_opts}</select>"
            f"<span class='dim' style='font-weight:700; user-select:none'>&rarr;</span>"
            f"<select name='dst_kind' aria-label='Target entity type' title='Target entity type (arrow head)'>"
            f"<option value=''>To: Any entity</option>{dst_kind_opts}</select>"
            f"<button class='sw-btn sw-btn-primary'>Filter</button>{clear_kg}</form></div>"
        )
        entity_cards: list[str] = []
        for n in kg_res["nodes"]:
            k_cls = _KIND_PILL_CLS.get(n["kind"], "")
            src_link = (
                f"<a href='/task/{n['source_task_id']}' style='font-size:.8rem'>task #{n['source_task_id']}</a>"
                if n.get("source_task_id") is not None
                else ""
            )
            rel_lines: list[str] = []
            for e in n.get("outgoing") or []:
                det = f" <span class='dim'>({_escape(e['detail'])})</span>" if e.get("detail") else ""
                rel_lines.append(
                    f"<div class='line'><span class='pill state-running'>{_escape(e['relation'])}</span> &rarr; "
                    f"<a href='/memory?tab=graph&q={quote_plus(e['target'])}'><b>{_escape(e['target'])}</b></a> "
                    f"<span class='dim'>[{_escape(e['target_kind'])}]</span>{det}</div>"
                )
            for e in n.get("incoming") or []:
                det = f" <span class='dim'>({_escape(e['detail'])})</span>" if e.get("detail") else ""
                rel_lines.append(
                    f"<div class='line'><a href='/memory?tab=graph&q={quote_plus(e['source'])}'><b>{_escape(e['source'])}</b></a> "
                    f"<span class='dim'>[{_escape(e['source_kind'])}]</span> "
                    f"<span class='pill state-queued'>{_escape(e['relation'])}</span> &rarr; this{det}</div>"
                )
            edges_block = f"<div class='sw-agent-feed' style='margin-top:.5rem'>{''.join(rel_lines)}</div>" if rel_lines else ""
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
        graph_qs = (
            f"q={quote_plus(q)}&kind={quote_plus(kind)}"
            f"&src_kind={quote_plus(src_kind)}&relation={quote_plus(relation)}&dst_kind={quote_plus(dst_kind)}&limit=140"
        )
        kind_colors_js = json.dumps(_KG_CANVAS_COLORS)
        legend_pills = "".join(
            f"<button type='button' class='sw-kg-pill' data-kg-kind='{k_name}'>"
            f"<span class='sw-kg-dot' style='background:{col}'></span>{k_name}</button>"
            for k_name, col in _KG_CANVAS_COLORS.items()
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
                var w = canvas.clientWidth || 720, h = canvas.clientHeight || 520;
                canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
                ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
              }}
              resize();
              window.addEventListener('resize', resize);

              function nodeRadius(n) {{ return Math.min(20, 7 + Math.sqrt(n.degree || 0) * 3.2); }}
              function isVisible(n) {{ return !hiddenKinds[n.kind]; }}
              function screenToWorld(sx, sy) {{
                var w = canvas.clientWidth, h = canvas.clientHeight;
                return {{ x: (sx - w/2) / cam.s - cam.x, y: (sy - h/2) / cam.s - cam.y }};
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
                var spanX = Math.max(80, maxX - minX + 100), spanY = Math.max(80, maxY - minY + 100);
                cam.s = Math.max(0.25, Math.min(2.0, Math.min(w / spanX, h / spanY)));
                cam.x = -(minX + maxX) / 2; cam.y = -(minY + maxY) / 2;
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
                    a.vx -= fx; a.vy -= fy; b.vx += fx; b.vy += fy;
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
                  s.vx += fx; s.vy += fy; t.vx -= fx; t.vy -= fy;
                }}
                for (var i = 0; i < nLen; i++) {{
                  var n = vis[i];
                  if (n.pinned) {{ n.vx = 0; n.vy = 0; continue; }}
                  n.vx -= n.x * 0.008 * alpha; n.vy -= n.y * 0.008 * alpha;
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
                  focusSet = {{}}; focusSet[focus.id] = true;
                  edges.forEach(function(e){{
                    if (e.src_id === focus.id) focusSet[e.dst_id] = true;
                    if (e.dst_id === focus.id) focusSet[e.src_id] = true;
                  }});
                }}
                ctx.save();
                ctx.translate(w/2, h/2); ctx.scale(cam.s, cam.s); ctx.translate(cam.x, cam.y);
                for (var k = 0; k < edges.length; k++) {{
                  var e = edges[k];
                  var s = byId[e.src_id], t = byId[e.dst_id];
                  if (!s || !t || !isVisible(s) || !isVisible(t)) continue;
                  var isFocusEdge = focus && (e.src_id === focus.id || e.dst_id === focus.id);
                  var isContra = e.relation === 'CONTRADICTS';
                  ctx.beginPath(); ctx.moveTo(s.x, s.y); ctx.lineTo(t.x, t.y);
                  if (isContra) ctx.strokeStyle = isFocusEdge ? '#f87171' : (focus ? 'rgba(248,113,113,0.18)' : 'rgba(248,113,113,0.65)');
                  else if (isFocusEdge) ctx.strokeStyle = dark ? 'rgba(125,211,252,0.85)' : 'rgba(2,132,199,0.85)';
                  else ctx.strokeStyle = focus ? (dark ? 'rgba(148,163,184,0.08)' : 'rgba(100,116,139,0.08)') : (dark ? 'rgba(148,163,184,0.28)' : 'rgba(100,116,139,0.28)');
                  ctx.lineWidth = (isFocusEdge ? 1.8 : 1.0) / cam.s; ctx.stroke();
                  if (isFocusEdge || cam.s > 0.85) {{
                    var ang = Math.atan2(t.y - s.y, t.x - s.x);
                    var tr = nodeRadius(t) + 2;
                    var ax = t.x - Math.cos(ang) * tr, ay = t.y - Math.sin(ang) * tr;
                    var al = (isFocusEdge ? 8 : 6) / cam.s;
                    ctx.beginPath(); ctx.moveTo(ax, ay);
                    ctx.lineTo(ax - al*Math.cos(ang - 0.42), ay - al*Math.sin(ang - 0.42));
                    ctx.lineTo(ax - al*Math.cos(ang + 0.42), ay - al*Math.sin(ang + 0.42));
                    ctx.closePath(); ctx.fillStyle = ctx.strokeStyle; ctx.fill();
                  }}
                  if (isFocusEdge) {{
                    var mx = (s.x + t.x) / 2, my = (s.y + t.y) / 2;
                    ctx.font = (10 / cam.s) + 'px system-ui, sans-serif';
                    ctx.fillStyle = isContra ? '#f87171' : (dark ? '#bae6fd' : '#0369a1');
                    ctx.textAlign = 'center'; ctx.fillText(e.relation, mx, my - 3 / cam.s);
                  }}
                }}
                var qLow = hlTerm.trim().toLowerCase();
                for (var i = 0; i < nodes.length; i++) {{
                  var n = nodes[i];
                  if (!isVisible(n)) continue;
                  var r = nodeRadius(n);
                  var col = COLORS[n.kind] || '#94a3b8';
                  var matched = qLow && ((n.name||'').toLowerCase().indexOf(qLow) !== -1 || (n.summary||'').toLowerCase().indexOf(qLow) !== -1);
                  var dimmed = (focusSet && !focusSet[n.id]) || (qLow && !matched && !focusSet);
                  ctx.globalAlpha = dimmed ? 0.16 : 1.0;
                  ctx.beginPath(); ctx.arc(n.x, n.y, r, 0, Math.PI * 2);
                  ctx.fillStyle = col; ctx.fill();
                  if (n === selected || n === hovered || matched) {{
                    ctx.lineWidth = 2.6 / cam.s;
                    ctx.strokeStyle = matched ? '#fef08a' : (dark ? '#ffffff' : '#0f172a');
                    ctx.stroke();
                  }}
                  if (!dimmed && (n === selected || n === hovered || matched || focusSet || n.degree >= 4 || cam.s >= 1.05)) {{
                    var lbl = n.name.length > 26 ? n.name.slice(0, 24) + '...' : n.name;
                    ctx.font = ((n === selected || n === hovered ? 12 : 10.5) / cam.s) + 'px system-ui, sans-serif';
                    ctx.fillStyle = dark ? '#e2e8f0' : '#0f172a';
                    ctx.textAlign = 'center'; ctx.fillText(lbl, n.x, n.y + r + 11 / cam.s);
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
                if (hit) {{ dragging = hit; hit.pinned = true; selected = hit; renderInspector(hit); alpha = Math.max(alpha, 0.25); }}
                else {{ panning = true; dragStart = {{x: sx, y: sy, cx: cam.x, cy: cam.y}}; }}
                canvas.classList.add('dragging');
              }});
              window.addEventListener('mousemove', function(ev){{
                var rect = canvas.getBoundingClientRect();
                var sx = ev.clientX - rect.left, sy = ev.clientY - rect.top;
                if (dragging) {{ var p = screenToWorld(sx, sy); dragging.x = p.x; dragging.y = p.y; alpha = Math.max(alpha, 0.2); }}
                else if (panning) {{ cam.x = dragStart.cx + (sx - dragStart.x) / cam.s; cam.y = dragStart.cy + (sy - dragStart.y) / cam.s; }}
                else {{ hovered = hitTest(sx, sy); canvas.style.cursor = hovered ? 'pointer' : 'grab'; }}
              }});
              window.addEventListener('mouseup', function(){{ dragging = null; panning = false; canvas.classList.remove('dragging'); }});
              canvas.addEventListener('dblclick', function(ev){{
                var rect = canvas.getBoundingClientRect();
                var hit = hitTest(ev.clientX - rect.left, ev.clientY - rect.top);
                if (hit) {{ hit.pinned = false; alpha = Math.max(alpha, 0.35); }}
              }});
              canvas.addEventListener('wheel', function(ev){{
                ev.preventDefault();
                cam.s = Math.max(0.2, Math.min(3.5, cam.s * (ev.deltaY < 0 ? 1.14 : 0.88)));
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
              var zIn = document.getElementById('kg-zoom-in'), zOut = document.getElementById('kg-zoom-out'), zFit = document.getElementById('kg-fit');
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

    def _render_semantic_tab(q: str, k: int, agent_type: str, max_distance: str, tab_bar: str) -> str:
        verified_tasks = store.get_tasks(["verified"])
        chunk_count = vectors.count() if vectors is not None else 0
        default_dist = getattr(vectors, "max_distance", None) if vectors is not None else None
        chunk_chars = getattr(vectors, "chunk_chars", 1500) if vectors is not None else 0
        chunk_overlap = getattr(vectors, "chunk_overlap", 200) if vectors is not None else 0
        verified_chars = sum(
            len(f"{t.title or ''}\n{t.description or ''}\n===RESULT===\n{t.result or ''}")
            for t in verified_tasks
        )
        verified_tokens = sum(
            max(1, len(f"{t.title or ''}\n{t.description or ''}\n===RESULT===\n{t.result or ''}") // 4)
            for t in verified_tasks
        )

        kpi_strip = (
            f"<div class='sw-kpi-grid'>"
            f"<div class='sw-card sw-kpi kpi-ok' style='margin:0'><div class='sw-stat-label'>Indexed Chunks</div>"
            f"<div class='sw-stat-value ok'>{chunk_count:,}</div><small>in ChromaDB vector store</small></div>"
            f"<div class='sw-card sw-kpi' style='margin:0'><div class='sw-stat-label'>Memory Tokens</div>"
            f"<div class='sw-stat-value'>~{verified_tokens:,}</div><small>{verified_chars:,} chars across {len(verified_tasks):,} verified</small></div>"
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

    @router.get("/memory", response_class=HTMLResponse)
    def memory(
        tab: str = "semantic",
        q: str = "",
        k: int = 10,
        agent_type: str = "",
        max_distance: str = "",
        kind: str = "",
        src_kind: str = "",
        relation: str = "",
        dst_kind: str = "",
    ) -> str:
        active_tab = "graph" if (tab or "").strip().lower() == "graph" else "semantic"
        tab_bar = (
            f"<div class='sw-fields'>"
            f"<a href='/memory' class='sw-btn{' sw-btn-primary' if active_tab == 'semantic' else ''}'>Semantic Search</a>"
            f"<a href='/memory?tab=graph' class='sw-btn{' sw-btn-primary' if active_tab == 'graph' else ''}'>"
            f"Knowledge Graph</a>"
            f"</div>"
        )
        if active_tab == "graph":
            return _render_kg_tab(
                q,
                kind,
                store.kg_stats(),
                tab_bar,
                src_kind=src_kind,
                relation=relation,
                dst_kind=dst_kind,
            )
        return _render_semantic_tab(q, k, agent_type, max_distance, tab_bar)

    return router
