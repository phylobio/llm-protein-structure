"""blog/figs/equiv_strip.html: rotating the protein changes the answers no more than asking again. Free.

Per protein (71), the spread of the 8 psi answers (median pairwise difference, results/equivariance/scored.tsv)
when the same file is sent 8 times and when the protein is rotated at random 8 times (answers rotated back).
Medians and the paired per-protein difference with 95% bootstrap intervals come from blog/figs/equivariance.html's
data (build/equivariance.py), so the numbers match the text.

    uv run python blog/build/equiv_strip.py
"""

import json
import re
from pathlib import Path

import pandas as pd

MODELS = [("claude-fable-5-2", "Fable 5.2", "fable"), ("claude-opus-5-5", "Opus 5.5", "opus55")]
d = pd.read_csv("results/equivariance/scored.tsv", sep="\t")
ref = json.loads(re.search(r"/\*DATA\*/(.*?)/\*END\*/", Path("blog/figs/equivariance.html").read_text(), re.S).group(1))

data = {"n": ref["n_prot"], "rep": ref["n_rep"], "models": []}
for m, name, var in MODELS:
    w = d[d.model == m].pivot(index="pdb", columns="cond", values="spread_psi")
    s, p = ref["summary"][m], ref["paired"][m]
    data["models"].append({"name": name, "color": var,
                           "rows": [{"label": "same file, asked 8 times", "v": [round(x, 2) for x in w.orig], "med": s["orig_spread_psi"]},
                                    {"label": "rotated at random, 8 times", "v": [round(x, 2) for x in w.rot], "med": s["rot_spread_psi"]}],
                           "diff": p["rot_minus_orig"], "text": p["text_minus_orig"]})

html = """<figure class="fig" id="equiv_strip">
<style>
#equiv_strip .es-top { display:flex; align-items:baseline; justify-content:space-between; gap:12px; flex-wrap:wrap; margin:0 0 4px; }
#equiv_strip .es-head { font-size:13.5px; font-weight:600; color:var(--ink); }
#equiv_strip .es-pills button { font:inherit; font-size:12.5px; border:1px solid var(--line); background:var(--bg); color:var(--body);
  border-radius:999px; padding:2px 10px; margin-left:4px; cursor:pointer; }
#equiv_strip .es-pills button.on { background:var(--ink); color:var(--bg); border-color:var(--ink); }
#equiv_strip svg { display:block; width:100%; font-family:var(--sans); overflow:visible; }
</style>
<div class="es-top"><div class="es-head">Rotating the protein changes the answers no more than asking again</div><div class="es-pills"></div></div>
<div class="es-chart"><svg></svg></div>
<figcaption></figcaption>
<script>
(() => {
const D = DATA;
const root = document.getElementById("equiv_strip"), box = root.querySelector(".es-chart"), svg = box.querySelector("svg");
const css = n => getComputedStyle(root).getPropertyValue("--" + n).trim();
const NS = "http://www.w3.org/2000/svg";
const el = (t, a, p) => { const e = document.createElementNS(NS, t); for (const k in a) e.setAttribute(k, a[k]); if (p) p.appendChild(e); return e; };
const XMAX = 15;
let cur = 0;
const pills = root.querySelector(".es-pills");
D.models.forEach((m, i) => { const b = document.createElement("button"); b.textContent = m.name; b.onclick = () => { cur = i; draw(); }; pills.appendChild(b); });
function draw() {
  [...pills.children].forEach((b, i) => b.classList.toggle("on", i === cur));
  const M = D.models[cur], col = css(M.color);
  svg.innerHTML = "";
  const W = box.clientWidth, narrow = W < 560, L = narrow ? 10 : 172, R = narrow ? 88 : 96, top = narrow ? 22 : 8, band = 64, gapRow = narrow ? 22 : 8;
  const H = top + 2 * (band + gapRow) + 34;
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`); svg.setAttribute("height", H);
  const X = v => L + Math.min(v, XMAX) / XMAX * (W - L - R);
  [0, 5, 10, 15].forEach(t => {
    el("line", { x1: X(t), x2: X(t), y1: top, y2: H - 30, stroke: css("line") }, svg);
    el("text", { x: X(t), y: H - 14, "text-anchor": "middle", "font-size": 11, fill: css("muted") }, svg).textContent = t + "°";
  });
  el("text", { x: narrow ? 0 : X(XMAX), y: H - 1, "text-anchor": narrow ? "start" : "end", "font-size": 11, fill: css("muted") }, svg).textContent =
    narrow ? "how far apart the 8 answers are (ψ)" : "how far apart the 8 answers are (ψ, per protein)";
  M.rows.forEach((r, i) => {
    const y0 = top + i * (band + gapRow) + (narrow ? 14 * (i + 1) : 0), yc = y0 + band / 2;
    el("text", narrow ? { x: 0, y: y0 - 4, "font-size": 12.5, fill: css("ink") } : { x: L - 12, y: yc + 4, "text-anchor": "end", "font-size": 13, fill: css("ink") }, svg).textContent = r.label;
    // a simple beeswarm: dots placed left to right, each moved up or down until it clears the ones before
    const placed = [], rad = 3.2;
    [...r.v].sort((a, b) => a - b).forEach(v => {
      const x = X(v); let dy = 0, k = 0;
      while (placed.some(p => Math.hypot(p[0] - x, p[1] - dy) < 2 * rad + 0.6)) { k++; dy = (k % 2 ? 1 : -1) * Math.ceil(k / 2) * (rad * 1.2); }
      placed.push([x, dy]);
      if (v > XMAX) el("path", { d: `M${x - 3},${yc + dy - 4} L${x + 4},${yc + dy} L${x - 3},${yc + dy + 4} Z`, fill: col, opacity: .55 }, svg);
      else el("circle", { cx: x, cy: yc + Math.max(-band / 2 + rad, Math.min(band / 2 - rad, dy)), r: rad, fill: col, opacity: .55 }, svg);
    });
    const [m] = r.med;
    el("line", { x1: X(m), x2: X(m), y1: y0 + 2, y2: y0 + band - 2, stroke: css("ink"), "stroke-width": 2.2 }, svg);
    el("text", { x: W - R + 10, y: yc + 4, "font-size": 13, "font-weight": 600, fill: css("ink") }, svg).textContent = `median ${m.toFixed(1)}°`;
  });
  const [dm, lo, hi] = M.diff, [tm, tlo, thi] = M.text, sg = v => (v >= 0 ? "+" : "\\u2212") + (Math.round(Math.abs(v) * 10 + 1e-9) / 10).toFixed(1);
  root.querySelector("figcaption").innerHTML =
    `${M.name}: each dot is one of ${D.n} proteins, sent ${D.rep} times as filed and ${D.rep} times rotated at random ` +
    `(the rotated answers rotated back); its position is how far apart those ${D.rep} answers are. Black bars: medians. ` +
    `Per protein, rotating changes this by ${sg(dm)}° (95% interval ${sg(lo)} to ${sg(hi)}); as a control, rewriting only the ` +
    `file's serial numbers and B-factors changes it by ${sg(tm)}° (${sg(tlo)} to ${sg(thi)}). Arrows: beyond ${XMAX}°.`;
}
draw(); new ResizeObserver(() => draw()).observe(box);
})();
</script>
</figure>
""".replace("DATA", json.dumps(data, separators=(",", ":")), 1)
Path("blog/figs/equiv_strip.html").write_text(html)
for m in data["models"]:
    print(m["name"], [r["med"] for r in m["rows"]], m["diff"])
