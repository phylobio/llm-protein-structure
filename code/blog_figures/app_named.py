"""blog/figs/app_named.html: next residue with and without the next amino acid named in the prompt. Free.

PDB, every structure rotated, the obscure and new proteins (81; 243 cuts); results/a (the prompt names no amino acid)
against results/a_named (the same cases, the prompt adds "which is GLU" and so on), every model run in both. An unread
reply counts as 180 degrees; median over cuts, 95% bootstrap over proteins, as build/core3.py. The fragment baseline
against the same baseline searching only stretches followed by the named amino acid (knn_named_psi_err).

    uv run python blog/build/app_named.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

RNG = np.random.default_rng(0)
MODELS = [("claude-fable-5-2", "Fable 5.2", "fable"), ("claude-opus-5-5", "Opus 5.5", "opus55"), ("claude-opus-5", "Opus 5", "opus5"),
          ("claude-opus-4-8", "Opus 4.8", "opus48"), ("claude-opus-4-7", "Opus 4.7", "opus47"), ("gpt-6.2-sol", "GPT-6.2 Sol", "gpt"),
          ("gpt-6.2-astra", "GPT-6.2 Astra", "astra"), ("gemini-4-carbon-or", "Gemini 4 Carbon", "carbon"),
          ("gemini-4-neon-or", "Gemini 4 Neon", "neon"), ("muse-spark-1.3", "Muse Spark 1.3", "muse"),
          ("deepseek-v4p1-flash", "DeepSeek V4.1 Flash", "kimi"), ("kimi-k3p1-pro", "Kimi K3.1 Pro", "kimi"),
          ("minimax-m3", "MiniMax M3", "kimi"), ("nemotron-3-ultra-nvfp4", "Nemotron 3 Ultra", "kimi"),
          ("qwen3p8-2p4t-a95b", "Qwen 3.8", "kimi")]


def ci(g: pd.DataFrame, col: str, n: int = 2000) -> list:
    groups = [v[col].to_numpy(float) for _, v in g.groupby("pdb")]
    est = np.median(np.concatenate(groups))
    boot = [np.median(np.concatenate([groups[i] for i in RNG.integers(0, len(groups), len(groups))])) for _ in range(n)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return [round(float(est), 1), round(float(lo), 1), round(float(hi), 1)]


def load(d: str) -> pd.DataFrame:
    s = pd.read_csv(f"{d}/scored.tsv", sep="\t")
    s = s[(s.fmt == "pdb") & s.tier.isin(["old", "recent"])].drop_duplicates(["model", "pdb", "k"], keep="last")
    s["psi"] = s.psi_err.fillna(180.0)
    return s.set_index(["model", "pdb", "k"])


old, new = load("results/a"), load("results/a_named")
rows = []
for m, label, var in MODELS:
    if m not in new.index.get_level_values(0):
        continue
    j = old.loc[m][["psi"]].join(new.loc[m][["psi"]], rsuffix="_named", how="inner").reset_index()
    assert len(j) == 243, (m, len(j))
    rows.append({"label": label, "color": var, "plain": ci(j, "psi"), "named": ci(j, "psi_named")})
base = new.reset_index().drop_duplicates(["pdb", "k"])
assert len(base) == 243
data = {"n": int(base.pdb.nunique()), "base": [ci(base, "knn_psi_err"), ci(base, "knn_named_psi_err")],
        "rows": sorted(rows, key=lambda r: r["plain"][0])}
for r in data["rows"]:
    print(f'{r["label"]:20s} {r["plain"]} -> {r["named"]}')
print("baseline", data["base"])

html = """<figure class="fig" id="app_named">
<style>
#app_named .an-head { font-size:13.5px; font-weight:600; color:var(--ink); margin:0 0 6px; }
#app_named svg { display:block; width:100%; font-family:var(--sans); overflow:visible; }
</style>
<div class="an-head">Told the next amino acid, no model clearly improves</div>
<div class="an-chart"><svg></svg></div>
<figcaption></figcaption>
<script>
(() => {
const D = DATA;
const root = document.getElementById("app_named"), box = root.querySelector(".an-chart"), svg = box.querySelector("svg");
const css = n => getComputedStyle(root).getPropertyValue("--" + n).trim();
const NS = "http://www.w3.org/2000/svg";
const el = (t, a, p) => { const e = document.createElementNS(NS, t); for (const k in a) e.setAttribute(k, a[k]); if (p) p.appendChild(e); return e; };
const XMAX = 30, TICKS = [0, 10, 20, 30];  // beyond 30 degrees, an arrow and the values
const halo = () => ({ stroke: css("bg"), "stroke-width": 4, "paint-order": "stroke", "stroke-linejoin": "round" });
function draw() {
  svg.innerHTML = "";
  const W = box.clientWidth, narrow = W < 560, L = narrow ? 134 : 150, R = narrow ? 74 : 84, rh = 26, top = 40;
  const H = top + D.rows.length * rh + 30;
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`); svg.setAttribute("height", H);
  const X = v => L + Math.min(v, XMAX) / XMAX * (W - L - R);
  TICKS.forEach(t => {
    el("line", { x1: X(t), x2: X(t), y1: top - 6, y2: H - 26, stroke: css("line") }, svg);
    el("text", { x: X(t), y: H - 10, "text-anchor": "middle", "font-size": 11, fill: css("muted") }, svg).textContent = t + "°";
  });
  const [b0, b1] = D.base.map(v => v[0]);
  el("line", { x1: X(b1), x2: X(b1), y1: top - 10, y2: H - 26, stroke: css("baseline"), "stroke-width": 1.6, "stroke-dasharray": "4 3" }, svg);
  el("text", { x: X(b1) + 4, y: top - 14, "font-size": 11, fill: css("muted") }, svg).textContent = `baseline ${b0}° → ${b1}°`;
  // key: open, not told; filled, told
  el("circle", { cx: 6, cy: 6, r: 4.5, fill: css("bg"), stroke: css("muted"), "stroke-width": 1.5 }, svg);
  el("text", { x: 15, y: 10, "font-size": 11.5, fill: css("muted") }, svg).textContent = "not told";
  el("circle", { cx: 80, cy: 6, r: 4.5, fill: css("muted") }, svg);
  el("text", { x: 89, y: 10, "font-size": 11.5, fill: css("muted") }, svg).textContent = "told the next amino acid";
  D.rows.forEach((r, i) => {
    const y = top + i * rh + rh / 2, col = css(r.color), [p, n] = [r.plain[0], r.named[0]];
    el("text", { x: L - 12, y: y + 4, "text-anchor": "end", "font-size": narrow ? 11.5 : 12.5, fill: css("ink") }, svg).textContent = r.label;
    el("line", { x1: X(r.named[1]), x2: X(r.named[2]), y1: y, y2: y, stroke: col, "stroke-width": 2, opacity: .35 }, svg);
    if (p > XMAX && n > XMAX) {
      const e = X(XMAX);
      el("path", { d: `M${e - 8},${y - 5} L${e},${y} L${e - 8},${y + 5} Z`, fill: col }, svg);
    } else {
      el("line", { x1: X(p), x2: X(n), y1: y, y2: y, stroke: col, "stroke-width": 1.4 }, svg);
      el("circle", { cx: X(p), cy: y, r: 4.5, fill: css("bg"), stroke: col, "stroke-width": 1.5 }, svg);
      el("circle", { cx: X(n), cy: y, r: 4.5, fill: col }, svg);
    }
    el("text", { x: W - R + (narrow ? 6 : 10), y: y + 4, "font-size": narrow ? 10.5 : 11.5, fill: css("muted") }, svg).textContent = `${p.toFixed(1)} → ${n.toFixed(1)}`;
  });
  root.querySelector("figcaption").innerHTML =
    `Next-residue ψ error, PDB, every structure rotated, on the ${D.n} obscure and new proteins; median over the same cuts with ` +
    `the prompt naming no amino acid (open) and naming the next one, such as “which is GLU” (filled); bar: 95% interval over proteins ` +
    `for the named prompt. Values in degrees on the right. Dashed: the fragment baseline, searching only stretches followed by the ` +
    `same amino acid. Arrow: beyond 30°.`;
}
draw(); new ResizeObserver(() => draw()).observe(box);
})();
</script>
</figure>
""".replace("DATA", json.dumps(data, separators=(",", ":")), 1)
Path("blog/figs/app_named.html").write_text(html)
