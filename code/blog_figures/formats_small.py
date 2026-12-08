"""blog/figs/formats_small.html: the same rotated coordinates as the PDB writes them (PDB, mmCIF) and as a plain
table (with and without the O atom), for Fable 5.2 and Opus 5.5. Free.

Next-residue psi error on the 71 proteins sent in all four layouts (results/a, the cuts that have table_o); an
unread reply counts as 180 degrees; median over cuts, 95% bootstrap over proteins, as build/core3.py.

    uv run python blog/build/formats_small.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

RNG = np.random.default_rng(0)
MODELS = [("claude-fable-5-2", "Fable 5.2", "fable"), ("claude-opus-5-5", "Opus 5.5", "opus55")]
GROUPS = [("As the PDB writes them", [("pdb", "PDB file"), ("cif", "mmCIF file")]),
          ("Same numbers, as a plain table", [("table", "table"), ("table_o", "table, with O atoms")])]


def ci(g: pd.DataFrame, col: str = "psi", n: int = 2000) -> list:
    groups = [v[col].to_numpy(float) for _, v in g.groupby("pdb")]
    est = np.median(np.concatenate(groups))
    boot = [np.median(np.concatenate([groups[i] for i in RNG.integers(0, len(groups), len(groups))])) for _ in range(n)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return [round(float(est), 1), round(float(lo), 1), round(float(hi), 1)]


a = pd.read_csv("results/a/scored.tsv", sep="\t")
a["psi"] = a.psi_err.fillna(180.0)
keep = set(map(tuple, a[a.fmt == "table_o"][["pdb", "k"]].drop_duplicates().to_numpy()))
a = a[[(p, k) in keep for p, k in zip(a.pdb, a.k)]]
base = a.drop_duplicates(["pdb", "k"])
data = {"n": int(base.pdb.nunique()), "base": ci(base, "knn_psi_err"), "models": [[n, v] for _, n, v in MODELS], "groups": []}
for title, fmts in GROUPS:
    rows = []
    for f, lab in fmts:
        rows.append({"label": lab, "v": [ci(a[(a.model == m) & (a.fmt == f)]) for m, _, _ in MODELS]})
    data["groups"].append({"title": title, "rows": rows})
for g in data["groups"]:
    for r in g["rows"]:
        print(g["title"], r["label"], r["v"])

html = """<figure class="fig" id="formats_small">
<style>
#formats_small .fs-head { font-size:13.5px; font-weight:600; color:var(--ink); margin:0 0 6px; }
#formats_small svg { display:block; width:100%; font-family:var(--sans); overflow:visible; }
</style>
<div class="fs-head">The same coordinates beat the baseline as PDB files, not as a table</div>
<div class="fs-chart"><svg></svg></div>
<figcaption></figcaption>
<script>
(() => {
const D = DATA;
const root = document.getElementById("formats_small"), box = root.querySelector(".fs-chart"), svg = box.querySelector("svg");
const css = n => getComputedStyle(root).getPropertyValue("--" + n).trim();
const NS = "http://www.w3.org/2000/svg";
const el = (t, a, p) => { const e = document.createElementNS(NS, t); for (const k in a) e.setAttribute(k, a[k]); if (p) p.appendChild(e); return e; };
const XMAX = 30, TICKS = [0, 10, 20, 30];  // the comparison that matters is near the baseline; beyond 30°, an arrow
const halo = () => ({ stroke: css("bg"), "stroke-width": 4, "paint-order": "stroke", "stroke-linejoin": "round" });
function draw() {
  svg.innerHTML = "";
  const W = box.clientWidth, narrow = W < 560, L = narrow ? 134 : 150, R = 16, rh = 38, gh = 30, top = 18;
  const H = top + D.groups.length * gh + D.groups.reduce((s, g) => s + g.rows.length * rh, 0) + 34;
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`); svg.setAttribute("height", H);
  const X = v => L + Math.min(v, XMAX) / XMAX * (W - L - R);
  TICKS.forEach(t => {
    el("line", { x1: X(t), x2: X(t), y1: top, y2: H - 28, stroke: css("line") }, svg);
    el("text", { x: X(t), y: H - 12, "text-anchor": "middle", "font-size": 11, fill: css("muted") }, svg).textContent = t + "°";
  });
  const [b] = D.base;
  el("line", { x1: X(b), x2: X(b), y1: top - 4, y2: H - 28, stroke: css("baseline"), "stroke-width": 1.6, "stroke-dasharray": "4 3" }, svg);
  el("text", { x: X(b) + 4, y: top - 6, "font-size": 11, fill: css("muted") }, svg).textContent = `baseline ${b}°`;
  let y = top, first = true;
  D.groups.forEach(g => {
    el("text", { x: 0, y: y + 18, "font-size": 12.5, "font-weight": 600, fill: css("ink") }, svg).textContent = g.title;
    y += gh;
    g.rows.forEach(r => {
      el("text", { x: L - 12, y: y + rh / 2 + 4, "text-anchor": "end", "font-size": 13, fill: css("ink") }, svg).textContent = r.label;
      r.v.forEach((v, k) => {
        const yy = y + rh / 2 + (k ? 7 : -7), col = css(D.models[k][1]);
        const op = v[2] >= b ? .45 : 1;  // faded: not clearly better than the baseline (the interval reaches it)
        const lab = (first ? D.models[k][0] + " " : "") + v[0].toFixed(1) + "°";
        if (v[1] < XMAX) el("line", { x1: X(v[1]), x2: X(v[2]), y1: yy, y2: yy, stroke: col, "stroke-width": 2, opacity: op }, svg);
        if (v[0] > XMAX) {  // off the axis: an arrow at its end, the value beside it
          const e = X(XMAX);
          el("path", { d: `M${e - 9},${yy - 6} L${e},${yy} L${e - 9},${yy + 6} Z`, fill: col, opacity: op }, svg);
          el("text", { x: e - 13, y: yy + 4, "text-anchor": "end", "font-size": 12, fill: col, "font-weight": first ? 600 : 400, ...halo() }, svg).textContent = lab + " →";
          return;
        }
        el("circle", { cx: X(v[0]), cy: yy, r: 5.5, fill: col, opacity: op }, svg);
        const right = X(v[2]) + 7 + 8 * lab.length < W;
        el("text", { x: right ? X(v[2]) + 7 : X(v[1]) - 7, y: yy + 4, "text-anchor": right ? "start" : "end", "font-size": 12, fill: col,
          "font-weight": first ? 600 : 400, ...halo() }, svg).textContent = lab;
      });
      first = false;
      y += rh;
    });
  });
  root.querySelector("figcaption").innerHTML =
    `Next-residue ψ error, every structure rotated at random, on the ${D.n} proteins sent in all four layouts; median with a 95% ` +
    `interval over proteins. The table has one row per residue ` +
    `with the N, CA and C coordinates, rounded to 0.01 Å (which moves backbone angles by about 0.2°); with O atoms it holds exactly the atoms of the PDB file. Dashed: copying the most similar ` +
    `stretches of known proteins; faded: not clearly better than that. Arrow: beyond 30°, value given.`;
}
draw(); new ResizeObserver(() => draw()).observe(box);
})();
</script>
</figure>
""".replace("DATA", json.dumps(data, separators=(",", ":")), 1)
Path("blog/figs/formats_small.html").write_text(html)
