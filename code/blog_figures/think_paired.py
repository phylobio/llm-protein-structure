"""blog/figs/think_paired.html: the same cases, with and without thinking. Free.

At medium effort Fable chooses per reply whether to think (reasoning tokens > 0 in the usage the provider
returned). The 123 new-protein cases (PDB, results/a_effort) split by that choice; each case's error at low effort
(results/a, no thinking) shows whether the cases it thought about were harder. Median psi error per row; the paired
change per case is the median of (medium - low).

    uv run python blog/build/think_paired.py
"""

import json
from pathlib import Path

import pandas as pd

M = "claude-fable-5-2-medium"
d = pd.read_csv("results/a_effort/scored.tsv", sep="\t")
a = pd.read_csv("results/a/scored.tsv", sep="\t")
low = a[(a.model == "claude-fable-5-2") & (a.fmt == "pdb")].set_index(["pdb", "k"]).psi_err.fillna(180.0)
rec = {r["id"]: r for r in map(json.loads, open(f"results/a_effort/{M}.jsonl"))}
s = d[d.model == M].copy()
assert s.psi_err.notna().all()
s["tok"] = [(rec[f"{p}:{k}:pdb"]["usage"].get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
            for p, k in zip(s.pdb, s.k)]
s["low"] = [low[(p, k)] for p, k in zip(s.pdb, s.k)]

groups = []
for thought, title in ((False, "Cases where Fable did not think"), (True, "Cases where Fable chose to think")):
    g = s[(s.tok > 0) == thought]
    groups.append({"title": f"{title} ({len(g)})", "tok": int(g.tok.median()),
                   "rows": [{"label": "low effort, no thinking", "v": g["low"].round(2).tolist(), "med": round(float(g["low"].median()), 1)},
                            {"label": "medium effort, " + ("thinking" if thought else "no thinking"), "v": g.psi_err.round(2).tolist(),
                             "med": round(float(g.psi_err.median()), 1), "hot": thought}],
                   "delta": round(float((g.psi_err - g["low"]).median()), 1)})
data = {"groups": groups, "n": len(s), "base": round(float(s.knn_psi_err.median()), 1)}

html = """<figure class="fig" id="think_paired">
<style>
#think_paired .tp-head { font-size:13.5px; font-weight:600; color:var(--ink); margin:0 0 4px; }
#think_paired svg { display:block; width:100%; font-family:var(--sans); overflow:visible; }
</style>
<div class="tp-head">The same cases get worse when Fable thinks</div>
<div class="tp-chart"><svg></svg></div>
<figcaption></figcaption>
<script>
(() => {
const D = DATA;
const root = document.getElementById("think_paired"), box = root.querySelector(".tp-chart"), svg = box.querySelector("svg");
const css = n => getComputedStyle(root).getPropertyValue("--" + n).trim();
const NS = "http://www.w3.org/2000/svg";
const el = (t, a, p) => { const e = document.createElementNS(NS, t); for (const k in a) e.setAttribute(k, a[k]); if (p) p.appendChild(e); return e; };
const XMAX = 60;
function draw() {
  svg.innerHTML = "";
  const W = box.clientWidth, narrow = W < 560, L = narrow ? 0 : 190, R = 96, band = 40, head = 24, gapG = 16;
  const rowsH = narrow ? band + 16 : band;
  const H = D.groups.length * (head + 2 * rowsH + gapG) + 30;
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`); svg.setAttribute("height", H);
  const X = v => L + Math.min(v, XMAX) / XMAX * (W - L - R);
  [0, 15, 30, 45, 60].forEach(t => {
    el("line", { x1: X(t), x2: X(t), y1: 0, y2: H - 28, stroke: css("line") }, svg);
    el("text", { x: X(t), y: H - 12, "text-anchor": "middle", "font-size": 11, fill: css("muted") }, svg).textContent = t + "°";
  });
  el("line", { x1: X(D.base), x2: X(D.base), y1: 0, y2: H - 28, stroke: css("baseline"), "stroke-width": 1.6, "stroke-dasharray": "4 3" }, svg);
  el("text", { x: X(D.base) + 4, y: H - 30, "font-size": 11, fill: css("muted") }, svg).textContent = `baseline ${D.base}°`;
  let y = 0;
  D.groups.forEach(g => {
    el("text", { x: 0, y: y + 16, "font-size": 12.5, "font-weight": 600, fill: css("ink") }, svg).textContent = g.title;
    y += head;
    g.rows.forEach(r => {
      const y0 = y + (narrow ? 16 : 0), yc = y0 + band / 2, col = css(r.hot ? "fable" : "baseline");
      el("text", narrow ? { x: 0, y: y0 - 3, "font-size": 12, fill: css("body") } : { x: L - 12, y: yc + 4, "text-anchor": "end", "font-size": 12.5, fill: css("body") }, svg).textContent = r.label;
      const placed = [], rad = 3;
      [...r.v].sort((a, b) => a - b).forEach(v => {
        const x = X(v); let dy = 0, k = 0;
        while (placed.some(p => Math.hypot(p[0] - x, p[1] - dy) < 2 * rad + 0.5)) { k++; dy = (k % 2 ? 1 : -1) * Math.ceil(k / 2) * rad * 1.15; }
        placed.push([x, dy]); dy = Math.max(-band / 2 + rad, Math.min(band / 2 - rad, dy));
        if (v > XMAX) el("path", { d: `M${x - 3},${yc + dy - 4} L${x + 4},${yc + dy} L${x - 3},${yc + dy + 4} Z`, fill: col, opacity: .6 }, svg);
        else el("circle", { cx: x, cy: yc + dy, r: rad, fill: col, opacity: .6 }, svg);
      });
      el("line", { x1: X(r.med), x2: X(r.med), y1: y0 + 2, y2: y0 + band - 2, stroke: css("ink"), "stroke-width": 2.2 }, svg);
      el("text", { x: W - R + 10, y: yc + 4, "font-size": 13, "font-weight": 600, fill: r.hot ? css("fable") : css("ink") }, svg).textContent = `median ${r.med.toFixed(1)}°`;
      y += rowsH;
    });
    y += gapG;
  });
  const [a, b] = D.groups, sg = v => (v >= 0 ? "+" : "\\u2212") + Math.abs(v).toFixed(1);
  root.querySelector("figcaption").innerHTML =
    `Fable 5.2, next residue on ${D.n} cases from new proteins, PDB. At medium effort Fable decides for each reply whether to think. ` +
    `Each dot is one case; its position is the ψ error. The top row of each pair is the same case at low effort, where Fable never thinks: ` +
    `the cases it chose to think about were not harder. Per case, the error changes by ${sg(a.delta)}° without thinking and ` +
    `${sg(b.delta)}° with it (medians; median ${b.tok} thinking tokens). Arrows: beyond ${XMAX}°.`;
}
draw(); new ResizeObserver(() => draw()).observe(box);
})();
</script>
</figure>
""".replace("DATA", json.dumps(data, separators=(",", ":")), 1)
Path("blog/figs/think_paired.html").write_text(html)
for g in groups:
    print(g["title"], [r["med"] for r in g["rows"]], g["delta"], g["tok"])
