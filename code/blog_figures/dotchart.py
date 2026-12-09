"""The dot chart every model comparison in the post uses (psi_pdb, asfiled, the appendix comparisons). Free.

One row per model, one panel per condition: median with a 95% interval, the value beside it; a dashed baseline per
panel where there is one, and a row faded when its interval reaches it (not clearly better); beyond the axis, an arrow
and the value. Stacked panels on narrow screens. write(id, head, caption, data) with data = {"cols": [{"title",
"base"?}], "rows": [{"label", "color", "vals": [[est, lo, hi] or None per panel], "bold"?}], "left", "rowh", "xmax",
"ticks"}.
"""

import json
from pathlib import Path

FIGS = Path("blog/figs")

TEMPLATE = """<figure class="fig" id="{id}">
<style>
#{id} .dc-head {{ display:flex; gap:18px; flex-wrap:wrap; font-size:13px; color:var(--muted); margin:0 0 6px; }}
#{id} .dc-head b {{ color:var(--ink); font-weight:600; }}
#{id} .dc-chart {{ position:relative; }}
#{id} svg {{ display:block; width:100%; overflow:visible; font-family:var(--sans); }}
#{id} .dc-tip {{ position:absolute; pointer-events:none; background:var(--bg); border:1px solid var(--line); border-radius:4px;
  padding:4px 8px; font-size:12px; line-height:1.4; color:var(--ink); width:max-content; opacity:0; transition:opacity .1s; z-index:2; }}
</style>
<div class="dc-head">{head}</div>
<div class="dc-chart"><svg></svg><div class="dc-tip"></div></div>
<figcaption>{caption}</figcaption>
<script>
(() => {{
const D = {data};
const root = document.getElementById("{id}");
const css = n => getComputedStyle(root).getPropertyValue("--" + n).trim();
const NS = "http://www.w3.org/2000/svg";
const el = (t, a, p) => {{ const e = document.createElementNS(NS, t); for (const k in a) e.setAttribute(k, a[k]); if (p) p.appendChild(e); return e; }};
const box = root.querySelector(".dc-chart"), svg = box.querySelector("svg"), tip = box.querySelector(".dc-tip");
function draw() {{
  svg.innerHTML = "";
  const W = box.clientWidth, narrow = W < 560;
  const cols = D.cols;  // stacked on narrow screens
  const L = narrow ? 150 : D.left, gap = 64, top = 44, rh = D.rowh, H0 = top + D.rows.length * rh + 30, H = narrow ? H0 * cols.length + 14 * (cols.length - 1) : H0;  // stacked: 14 px between cards
  const pw = narrow ? W - L - 10 : (W - L - gap * (cols.length - 1) - 10) / cols.length;
  svg.setAttribute("viewBox", `0 0 ${{W}} ${{H}}`); svg.setAttribute("height", H);
  const labels = g => D.rows.forEach((r, i) => {{
    const y = top + i * rh + rh / 2;
    if (r.sep) el("line", {{ x1: 0, x2: W, y1: y - rh / 2, y2: y - rh / 2, stroke: css("line") }}, g);
    el("text", {{ x: L - 10, y: y + 4, "text-anchor": "end", "font-size": 13, fill: css("ink"), "font-weight": r.bold ? 600 : 400 }}, g).textContent = r.label;
  }});
  cols.forEach((c, j) => {{
    const g = narrow ? el("g", {{ transform: `translate(0,${{j * (H0 + 14)}})` }}, svg) : svg;
    const x0 = narrow ? L : L + j * (pw + gap), X = v => x0 + Math.min(v, D.xmax) / D.xmax * pw;
    if (narrow || !j) labels(g);
    // each panel its own title, centered over a rule that spans it, and its own axis line: two panels, not one chart
    if (cols.length > 1) {{  // one panel: the figure's own head names it
      el("text", {{ x: x0 + pw / 2, y: 14, "text-anchor": "middle", "font-size": 13, "font-weight": 600, fill: css("ink") }}, g).textContent = c.title;
      el("line", {{ x1: x0, x2: x0 + pw, y1: 22, y2: 22, stroke: css("ink"), "stroke-opacity": .35 }}, g);
    }}
    el("line", {{ x1: x0, x2: x0 + pw, y1: H0 - 26, y2: H0 - 26, stroke: css("muted"), "stroke-opacity": .6 }}, g);
    D.ticks.forEach(t => {{
      el("line", {{ x1: X(t), x2: X(t), y1: top - 6, y2: H0 - 26, stroke: css("line") }}, g);
      el("text", {{ x: X(t), y: H0 - 10, "text-anchor": "middle", "font-size": 11, fill: css("muted") }}, g).textContent = t + "°";
    }});
    if (c.base) {{
      const [b] = c.base;
      el("line", {{ x1: X(b), x2: X(b), y1: top - 6, y2: H0 - 26, stroke: css("baseline"), "stroke-width": 2, "stroke-dasharray": "4 3" }}, g);
      el("text", {{ x: X(b) + 4, y: top - 10, "font-size": 11, fill: css("muted") }}, g).textContent = `baseline ${{b}}°`;
    }}
    D.rows.forEach((r, i) => {{
      const v = r.vals[j]; if (!v) return;
      const y = top + i * rh + rh / 2, col = css(r.color) || css("ink");
      const fade = c.base && v[2] >= c.base[0];  // clearly better only if the whole interval is below the baseline
      const op = fade ? .45 : 1, off = v[0] > D.xmax;
      if (v[1] < D.xmax) el("line", {{ x1: X(v[1]), x2: X(v[2]), y1: y, y2: y, stroke: col, "stroke-width": 2, opacity: op }}, g);
      if (off) {{  // beyond the axis: an arrow at its end, the value beside it
        const e = x0 + pw;
        el("path", {{ d: `M${{e - 9}},${{y - 6}} L${{e}},${{y}} L${{e - 9}},${{y + 6}} Z`, fill: col, opacity: op }}, g);
        el("text", {{ x: e - 13, y: y + 4, "text-anchor": "end", "font-size": 12, fill: css("muted") }}, g).textContent = v[0].toFixed(1) + "° →";
      }} else {{
        el("circle", {{ cx: X(v[0]), cy: y, r: 5.5, fill: col, opacity: op }}, g);
        const right = v[2] < D.xmax * 0.8;
        el("text", {{ x: right ? X(v[2]) + 6 : X(v[1]) - 6, y: y + 4, "text-anchor": right ? "start" : "end", "font-size": 12, fill: css("muted") }}, g).textContent = v[0].toFixed(1) + "°";
      }}
      const hit = el("rect", {{ x: x0, y: y - rh / 2, width: pw, height: rh, fill: "transparent" }}, g);
      hit.addEventListener("mousemove", e => {{
        const b = box.getBoundingClientRect();
        tip.innerHTML = `<b>${{r.label}}</b>, ${{c.title}}<br>median ${{v[0]}}° (95% ${{v[1]}}–${{v[2]}}°)`;
        tip.style.left = Math.min(e.clientX - b.left + 12, W - 220) + "px"; tip.style.top = (e.clientY - b.top + 12) + "px"; tip.style.opacity = 1;
      }});
      hit.addEventListener("mouseleave", () => tip.style.opacity = 0);
    }});
  }});
}}
draw(); new ResizeObserver(draw).observe(box);
}})();
</script>
</figure>
"""


def write(id_: str, head: str, caption: str, data: dict) -> None:
    (FIGS / f"{id_}.html").write_text(TEMPLATE.format(id=id_, head=head, caption=caption,
                                                      data=json.dumps(data, separators=(",", ":"))))
