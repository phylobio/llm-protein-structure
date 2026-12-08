"""blog/figs/app_equiv_all.html: does each model's next residue rotate with the protein? Free.

results/equivariance/scored.tsv (scripts/analysis/score_equivariance.py): per protein (71, PDB), the spread of the 8 psi
answers (median pairwise difference) when the same file is sent 8 times and when the protein is rotated at random 8
times (answers rotated back). Per model, the median over proteins of rotated minus same file, with a 95% bootstrap
interval; text edited (serials and B-factors) minus same file as the reference. Fable 5.2 and Opus 5.5 take their
values from blog/figs/equivariance.html (build/equivariance.py), so they match the text; the others are bootstrapped
here (seed 0, per model). Muse Spark 1.3 is left out: its answers to the same file already differ by about 96 degrees.
The next-residue error is the median psi error of the answers to the same file.

    uv run python blog/build/app_equiv_all.py
"""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

MODELS = [("claude-fable-5-2", "Fable 5.2", "fable"), ("claude-opus-5-5", "Opus 5.5", "opus55"), ("claude-opus-5", "Opus 5", "opus5"),
          ("claude-opus-4-8", "Opus 4.8", "opus48"), ("claude-opus-4-7", "Opus 4.7", "opus47"), ("gpt-6.2-sol", "GPT-6.2 Sol", "gpt"),
          ("gpt-6.2-astra", "GPT-6.2 Astra", "astra"), ("gemini-4-carbon-or", "Gemini 4 Carbon", "carbon"),
          ("gemini-4-neon-or", "Gemini 4 Neon", "neon"), ("deepseek-v4p1-flash", "DeepSeek V4.1 Flash", "kimi"),
          ("qwen3p8-2p4t-a95b", "Qwen 3.8", "kimi"), ("minimax-m3", "MiniMax M3", "kimi"),
          ("nemotron-3-ultra-nvfp4", "Nemotron 3 Ultra", "kimi"), ("kimi-k3p1-pro", "Kimi K3.1 Pro", "kimi")]
d = pd.read_csv("results/equivariance/scored.tsv", sep="\t")
ref = json.loads(re.search(r"/\*DATA\*/(.*?)/\*END\*/", Path("blog/figs/equivariance.html").read_text(), re.S).group(1))


def boot(v: pd.Series, rng: np.random.Generator) -> list:
    v = np.asarray(v.dropna())
    m = [np.median(rng.choice(v, len(v))) for _ in range(2000)]
    lo, hi = np.percentile(m, [2.5, 97.5])
    return [round(float(np.median(v)), 1), round(float(lo), 1), round(float(hi), 1)]


rows = []
for m, name, var in MODELS:
    w = d[d.model == m].pivot(index="pdb", columns="cond", values=["spread_psi", "acc_psi"])
    assert len(w) == 71, (m, len(w))
    if m in ref["paired"]:
        rot, text = ([round(x, 1) for x in ref["paired"][m][k]] for k in ("rot_minus_orig", "text_minus_orig"))
    else:
        rng = np.random.default_rng(0)
        rot, text = boot(w["spread_psi"].rot - w["spread_psi"].orig, rng), boot(w["spread_psi"].text - w["spread_psi"].orig, rng)
    rows.append({"label": name, "color": var, "rot": rot, "text": text, "err": round(float(w["acc_psi"].orig.median()), 1)})
rows.sort(key=lambda r: r["rot"][0])
for r in rows:
    print(f'{r["label"]:20s} rot {r["rot"]}  text {r["text"]}  error {r["err"]}')
data = {"rows": rows}

html = """<figure class="fig" id="app_equiv_all">
<style>
#app_equiv_all .ae-head { font-size:13.5px; font-weight:600; color:var(--ink); margin:0 0 6px; }
#app_equiv_all svg { display:block; width:100%; font-family:var(--sans); overflow:visible; }
</style>
<div class="ae-head">Fable's answer moves with the protein; open-weight models' answers depend on the frame</div>
<div class="ae-chart"><svg></svg></div>
<figcaption></figcaption>
<script>
(() => {
const D = DATA;
const root = document.getElementById("app_equiv_all"), box = root.querySelector(".ae-chart"), svg = box.querySelector("svg");
const css = n => getComputedStyle(root).getPropertyValue("--" + n).trim();
const NS = "http://www.w3.org/2000/svg";
const el = (t, a, p) => { const e = document.createElementNS(NS, t); for (const k in a) e.setAttribute(k, a[k]); if (p) p.appendChild(e); return e; };
const XMIN = -5, XMAX = 30, TICKS = [0, 10, 20, 30];  // beyond 30 degrees, an arrow and the value
function draw() {
  svg.innerHTML = "";
  const W = box.clientWidth, narrow = W < 560, L = narrow ? 134 : 150, R = narrow ? 64 : 96, rh = 26, top = 34;
  const H = top + D.rows.length * rh + 30;
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`); svg.setAttribute("height", H);
  const X = v => L + (Math.max(XMIN, Math.min(v, XMAX)) - XMIN) / (XMAX - XMIN) * (W - L - R);
  TICKS.forEach(t => {
    el("line", { x1: X(t), x2: X(t), y1: top - 6, y2: H - 26, stroke: t ? css("line") : css("muted"), "stroke-width": t ? 1 : 1.2 }, svg);
    el("text", { x: X(t), y: H - 10, "text-anchor": "middle", "font-size": 11, fill: css("muted") }, svg).textContent = (t ? "+" : "") + t + "°";
  });
  el("rect", { x: 0, y: 2, width: 9, height: 9, fill: css("baseline") }, svg);
  el("text", { x: 14, y: 10.5, "font-size": 11.5, fill: css("muted") }, svg).textContent = "text edited, for reference";
  el("text", { x: W, y: 10.5, "text-anchor": "end", "font-size": 11.5, fill: css("muted") }, svg).textContent = narrow ? "error" : "next-residue error";
  D.rows.forEach((r, i) => {
    const y = top + i * rh + rh / 2, col = css(r.color), [v, lo, hi] = r.rot;
    el("text", { x: L - 12, y: y + 4, "text-anchor": "end", "font-size": narrow ? 11.5 : 12.5, fill: css("ink") }, svg).textContent = r.label;
    el("rect", { x: X(r.text[0]) - 3.5, y: y + 4, width: 7, height: 7, fill: css("baseline") }, svg);
    if (lo < XMAX) el("line", { x1: X(lo), x2: X(hi), y1: y, y2: y, stroke: col, "stroke-width": 2, opacity: .5 }, svg);
    if (v > XMAX) {
      const e = X(XMAX);
      el("path", { d: `M${e - 8},${y - 5} L${e},${y} L${e - 8},${y + 5} Z`, fill: col }, svg);
      el("text", { x: e - 12, y: y + 4, "text-anchor": "end", "font-size": 11.5, fill: css("muted") }, svg).textContent = `+${v.toFixed(0)}° →`;
    } else {
      el("circle", { cx: X(v), cy: y, r: 5, fill: col }, svg);
    }
    el("text", { x: W, y: y + 4, "text-anchor": "end", "font-size": narrow ? 10.5 : 11.5, fill: css("muted") }, svg).textContent = r.err.toFixed(0) + "°";
  });
  root.querySelector("figcaption").innerHTML =
    `Next residue, PDB, 71 proteins. Each protein sent 8 times as filed and rotated at random 8 times (answers rotated back); ` +
    `dot: how much more the 8 ψ answers differ when rotated, median over proteins with a 95% interval. Near 0, the answer ` +
    `moves with the protein; far from 0, it depends on the frame. Gray: the same for a text-only rewrite (serial numbers, ` +
    `B-factors). Right: next-residue ψ error. Muse Spark 1.3 is left out: its answers to the same file already differ by about 96°.`;
}
draw(); new ResizeObserver(() => draw()).observe(box);
})();
</script>
</figure>
""".replace("DATA", json.dumps(data, separators=(",", ":")), 1)
Path("blog/figs/app_equiv_all.html").write_text(html)
