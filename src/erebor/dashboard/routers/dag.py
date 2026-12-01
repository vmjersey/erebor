"""Task Dependency DAG page and JSON API."""
from __future__ import annotations

import json

from fastapi import APIRouter
from fastapi.responses import HTMLResponse, Response

from ..context import DashboardContext
from ..rendering import _base_html, _end_html, _no_store_json

_DAG_STATE_COLORS: dict[str, str] = {
    "verified": "#4ade80",
    "running": "#38bdf8",
    "completed": "#fbbf24",
    "queued": "#94a3b8",
    "proposed": "#a5b4fc",
    "failed": "#f87171",
    "removed": "#475569",
}


def build_dag_router(ctx: DashboardContext) -> APIRouter:
    router = APIRouter()
    store = ctx.store

    @router.get("/dag/api")
    def dag_api() -> Response:
        return _no_store_json(store.get_dag_data())

    @router.get("/dag", response_class=HTMLResponse)
    def dag_page() -> str:
        dag = store.get_dag_data()
        n_nodes = len(dag["nodes"])
        n_edges = len(dag["edges"])
        max_d = max((n["depth"] for n in dag["nodes"]), default=0)
        state_colors_js = json.dumps(_DAG_STATE_COLORS)
        legend = "".join(
            f"<span class='sw-kg-pill' style='cursor:default'><span class='sw-kg-dot' style='background:{col}'></span>{st}</span>"
            for st, col in _DAG_STATE_COLORS.items()
            if st != "removed"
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

    return router
