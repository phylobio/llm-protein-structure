"""blog/figs/dock_blind.html: docking with no clue at all. Free.

Chain B moved off chain A and turned; no contacts; the answer is the rigid move R, t (fmt pdb_pose), low effort.
Share acceptable (DockQ >= 0.23) on famous (20) and obscure (20) complexes (results/dock_old) and on 44 released
after every model's cutoff (results/dock_pose).

    uv run python blog/build/dock_blind.py
"""

import json
from pathlib import Path

import pandas as pd

MODELS = [("claude-fable-5-2", "Fable 5.2", "fable"), ("gpt-6.2-astra", "GPT-6.2 Astra", "astra"),
          ("gpt-6.2-sol", "GPT-6.2 Sol", "gpt"), ("muse-spark-1.3", "Muse Spark 1.3", "muse"),
          ("claude-opus-5-5", "Opus 5.5", "opus55")]
SETS = [("famous", "Well-known", "results/dock_old"), ("obscure", "Obscure", "results/dock_old"),
        ("new", "New, after every cutoff", "results/dock_pose")]

rows = []
for m, name, var in MODELS:
    cells = []
    for tier, _, d in SETS:
        s = pd.read_csv(f"{d}/scored.tsv", sep="\t")
        s = s[(s.model == m) & (s.fmt == "pdb_pose") & (s.hints_n == 0) & (s.tier == tier)]
        assert len(s) in (20, 44), (m, tier, len(s))
        cells.append([int((s.dockq >= 0.23).sum()), len(s)])
    rows.append({"label": name, "color": var, "cells": cells})
data = {"sets": [lab for _, lab, _ in SETS], "rows": rows}

html = """<figure class="fig" id="dock_blind">
<style>
#dock_blind .db-head { font-size:13.5px; font-weight:600; color:var(--ink); margin:0 0 6px; }
#dock_blind svg { display:block; width:100%; font-family:var(--sans); overflow:visible; }
#dock_blind .db-key { display:flex; flex-wrap:wrap; gap:4px 16px; font-size:12.5px; color:var(--body); margin:0 0 4px; }
#dock_blind .db-key span { display:inline-flex; align-items:center; gap:6px; }
#dock_blind .db-key i { width:11px; height:11px; border-radius:2px; display:inline-block; }
</style>
<div class="db-head">With no contacts, only remembered complexes are put back</div>
<div class="db-key"></div>
<div class="db-chart"><svg></svg></div>
<figcaption>Share of complexes where the model put chain B back acceptably (DockQ ≥ 0.23), answering with the rigid
move (<i>R</i>, <i>t</i>). Well-known and obscure: 20 complexes each, from before every model's cutoff. New: 44 released
after it. The number above each bar is how many complexes were put back.</figcaption>
<script>
(() => {
const D = DATA;
const root = document.getElementById("dock_blind"), box = root.querySelector(".db-chart"), svg = box.querySelector("svg");
const css = n => getComputedStyle(root).getPropertyValue("--" + n).trim();
const NS = "http://www.w3.org/2000/svg";
const el = (t, a, p) => { const e = document.createElementNS(NS, t); for (const k in a) e.setAttribute(k, a[k]); if (p) p.appendChild(e); return e; };
const XMAX = 0.5;
const SETOP = [1, 0.5, 0.2], SETLAB = ["well-known (20)", "obscure (20)", "new, after every cutoff (44)"];
root.querySelector(".db-key").innerHTML = SETLAB.map((t, j) => `<span><i style="background:var(--ink);opacity:${SETOP[j]}"></i>${t}</span>`).join("") +
  `<span style="color:var(--muted)">· bar colour: the model</span>`;
function draw() {
  svg.innerHTML = "";
  const W = box.clientWidth, L = 40, R = 8, top = 16, ph = 170, B = 30;
  const H = top + ph + B;
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`); svg.setAttribute("height", H); 
  const Y = v => top + ph - Math.min(v, XMAX) / XMAX * ph;
  [0, 0.25, 0.5].forEach(t => {
    el("line", { x1: L, x2: W - R, y1: Y(t), y2: Y(t), stroke: css("line"), "stroke-dasharray": t ? "2 3" : "" }, svg);
    el("text", { x: L - 6, y: Y(t) + 4, "text-anchor": "end", "font-size": 11, fill: css("muted") }, svg).textContent = Math.round(t * 100) + "%";
  });
  const ns = D.sets.length, gw = (W - L - R) / D.rows.length, bw = Math.min(24, (gw - (gw < 90 ? 10 : 30)) / ns), fs = bw < 18 ? 9.5 : 10.5;
  const short = n => gw < 110 ? n.replace(/^GPT-6\\.2 /, "").replace(/ [\\d.]+$/, "").replace(" Spark", "") : n;
  D.rows.forEach((r, i) => {
    const g0 = L + i * gw + (gw - ns * bw) / 2;
    r.cells.forEach(([k, m], j) => {
      const x = g0 + j * bw, y = Y(k / m), yb = Math.min(y, Y(0) - 1.5);
      const b = el("rect", { x: x + 1.5, y: yb, width: bw - 3, height: Y(0) - yb, fill: css(r.color), "fill-opacity": SETOP[j], stroke: css(r.color), "stroke-opacity": j ? 0.6 : 0, "stroke-width": 1, rx: 1.5 }, svg);
      el("title", {}, b).textContent = `${r.label}, ${SETLAB[j]}: ${k}/${m}`;
      el("text", { x: x + bw / 2, y: yb - 4, "text-anchor": "middle", "font-size": fs, fill: css("muted") }, svg).textContent = k;
    });
    el("text", { x: L + i * gw + gw / 2, y: top + ph + 18, "text-anchor": "middle", "font-size": 12.5, "font-weight": i === 0 ? 600 : 400,
      fill: css("ink") }, svg).textContent = short(r.label);
  });
}
draw(); new ResizeObserver(draw).observe(box);
})();
</script>
</figure>
""".replace("DATA", json.dumps(data, separators=(",", ":")), 1)
Path("blog/figs/dock_blind.html").write_text(html)
for r in rows:
    print(r["label"], r["cells"])
