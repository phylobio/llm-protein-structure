"""blog/figs/think_scatter.html: each case with thinking (x) against the same case at low effort, where Fable never
thinks (y). Free.

Fable 5.2, next residue, 123 new-protein cases, PDB; psi error (results/a for low, results/a_effort for medium and
high). Left: medium effort, where Fable chooses per reply whether to think (reasoning tokens > 0 in the usage the
provider returned); the cases it did not think about are the control. Right: high effort, where it always thinks.
Linear axes, both to 180 degrees, the largest possible error.

    uv run python blog/build/think_scatter.py
"""

import json
from pathlib import Path

import pandas as pd

d = pd.read_csv("results/a_effort/scored.tsv", sep="\t")
a = pd.read_csv("results/a/scored.tsv", sep="\t")
low = a[(a.model == "claude-fable-5-2") & (a.fmt == "pdb")].set_index(["pdb", "k"]).psi_err.fillna(180.0)


def panel(level: str) -> dict:
    m = f"claude-fable-5-2-{level}"
    rec = {r["id"]: r for r in map(json.loads, open(f"results/a_effort/{m}.jsonl"))}
    s = d[d.model == m].copy()
    assert s.psi_err.notna().all() and len(s) == 123
    s["tok"] = [(rec[f"{p}:{k}:pdb"]["usage"].get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
                for p, k in zip(s.pdb, s.k)]
    s["low"] = [low[(p, k)] for p, k in zip(s.pdb, s.k)]
    out = {"level": level, "pts": [[round(float(x), 2), round(float(y), 2), int(t > 0)] for x, y, t in zip(s.psi_err, s["low"], s.tok)]}
    for key, g in (("think", s[s.tok > 0]), ("no", s[s.tok == 0])):
        out[key] = {"worse": int((g.psi_err > g["low"]).sum()), "n": len(g),
                    "low": round(float(g["low"].median()), 1) if len(g) else None,
                    "eff": round(float(g.psi_err.median()), 1) if len(g) else None}
    return out


data = {"panels": [panel("medium"), panel("high")]}
for p in data["panels"]:
    print(p["level"], p["think"], p["no"])

html = """<figure class="fig" id="think_scatter">
<style>
#think_scatter .ts-head { font-size:13.5px; font-weight:600; color:var(--ink); margin:0 0 4px; }
#think_scatter svg { display:block; width:100%; font-family:var(--sans); overflow:visible; }
</style>
<div class="ts-head">The same cases get worse when Fable thinks</div>
<div class="ts-wrap"><svg></svg></div>
<figcaption></figcaption>
<script>
(() => {
const D = DATA;
const root = document.getElementById("think_scatter"), box = root.querySelector(".ts-wrap"), svg = box.querySelector("svg");
const css = n => getComputedStyle(root).getPropertyValue("--" + n).trim();
const NS = "http://www.w3.org/2000/svg";
const el = (t, a, p) => { const e = document.createElementNS(NS, t); for (const k in a) e.setAttribute(k, a[k]); if (p) p.appendChild(e); return e; };
const XH = 180, YH = 180, XT = [0, 45, 90, 135, 180], YT = [0, 45, 90, 135, 180];
const TITLE = { medium: "Medium effort: Fable decides whether to think", high: "High effort: Fable always thinks" };
const f1 = v => v.toFixed(1);
function draw() {
  svg.innerHTML = "";
  const W = box.clientWidth, narrow = W < 600, L = 44, gap = 36, B = 40, head = 22;
  const S = narrow ? W - L - 8 : (W - 2 * L - gap - 16) / 2, SH = S;
  const H = narrow ? 2 * (head + SH + B) : head + SH + B;
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`); svg.setAttribute("height", H);
  const halo = { stroke: css("bg"), "stroke-width": 4, "paint-order": "stroke", "stroke-linejoin": "round" };
  D.panels.forEach((P, j) => {
    const x0 = narrow ? L : L + j * (S + L + gap), y0 = narrow ? j * (head + SH + B) + head : head;
    const X = v => x0 + Math.min(v, XH) / XH * S, Y = v => y0 + SH - Math.min(v, YH) / YH * SH;
    el("text", { x: x0 - L + 4, y: y0 - 8, "font-size": 12.5, "font-weight": 600, fill: css("ink") }, svg).textContent = TITLE[P.level];
    XT.forEach(t => {
      el("line", { x1: X(t), x2: X(t), y1: y0, y2: y0 + SH, stroke: css("line") }, svg);
      el("text", { x: X(t), y: y0 + SH + 15, "text-anchor": "middle", "font-size": 11, fill: css("muted") }, svg).textContent = t + "°";
    });
    YT.forEach(t => {
      el("line", { x1: x0, x2: x0 + S, y1: Y(t), y2: Y(t), stroke: css("line") }, svg);
      el("text", { x: x0 - 6, y: Y(t) + 4, "text-anchor": "end", "font-size": 11, fill: css("muted") }, svg).textContent = t + "°";
    });
    el("line", { x1: X(0), y1: Y(0), x2: X(180), y2: Y(180), stroke: css("muted"), "stroke-width": 1.2, "stroke-dasharray": "4 3" }, svg);
    el("text", { x: X(100), y: Y(108), "text-anchor": "end", "font-size": 11, fill: css("muted"), ...halo }, svg).textContent = "same error at both";
    el("text", { x: x0 + S / 2, y: y0 + SH + 33, "text-anchor": "middle", "font-size": 12, fill: css("body") }, svg).textContent =
      `ψ error at ${P.level} effort`;
    const yc = y0 + SH / 2, yx = x0 - 34;
    el("text", { x: yx, y: yc, "text-anchor": "middle", "font-size": 12, fill: css("body"), transform: `rotate(-90 ${yx} ${yc})` }, svg).textContent =
      "low effort, no thinking";
    P.pts.filter(p => !p[2]).forEach(p => el("circle", { cx: X(p[0]), cy: Y(p[1]), r: 2.6, fill: css("baseline"), opacity: .25 }, svg));
    P.pts.filter(p => p[2]).forEach(p => el("circle", { cx: X(p[0]), cy: Y(p[1]), r: 3.4, fill: css("fable"), opacity: .8 }, svg));
    // the two sides of the line: above, thinking helped; below, it hurt
    el("text", { x: X(4), y: Y(166), "font-size": 12.5, "font-weight": 600, fill: css("muted"), ...halo }, svg).textContent = "better with thinking";
    el("text", { x: X(4), y: Y(152), "font-size": 12, fill: css("muted"), ...halo }, svg).textContent = `${P.think.n - P.think.worse} of ${P.think.n} thinking cases`;
    el("text", { x: X(176), y: Y(62), "text-anchor": "end", "font-size": 12.5, "font-weight": 600, fill: css("fable"), ...halo }, svg).textContent = "worse with thinking";
    el("text", { x: X(176), y: Y(48), "text-anchor": "end", "font-size": 12, fill: css("fable"), ...halo }, svg).textContent = `${P.think.worse} of ${P.think.n} thinking cases`;
  });
  const [m, h] = D.panels;
  root.querySelector("figcaption").innerHTML =
    `Fable 5.2, next residue, ${m.pts.length} cases from new proteins, PDB. Each dot is one case: its ψ error with more effort (x) ` +
    `against the same case at low effort, where Fable never thinks on this task (y). At medium effort: <b style="color:var(--fable)">red</b>, ` +
    `the ${m.think.n} cases where Fable chose to think, median ${f1(m.think.low)}° without thinking and ${f1(m.think.eff)}° with it; ` +
    `<span style="color:var(--muted)">gray</span>, the ${m.no.n} where it did not, ${m.no.worse} of them worse, as asking the same ` +
    `question twice would give. At high effort, where Fable thinks every time: ${h.think.worse} of ${h.think.n} worse, median ` +
    `${f1(h.think.low)}° to ${f1(h.think.eff)}°. Both axes run to 180°, the largest possible error. Dashed: the same error at both settings.`;
}
draw(); new ResizeObserver(() => draw()).observe(box);
})();
</script>
</figure>
""".replace("DATA", json.dumps(data, separators=(",", ":")), 1)
Path("blog/figs/think_scatter.html").write_text(html)
