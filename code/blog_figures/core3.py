"""Three small dot charts for sections 1 and 2 of the post. Free.

  psi_pdb       next-residue psi error in PDB, every model, all and new proteins, with the baseline
  asfiled       the same 71 proteins in PDB, as filed (results/a_orig) and rotated at random (results/a)

Estimates follow build/psi.py: an unread reply counts as 180 degrees, the median over all cuts, a 95%
bootstrap over proteins.

    uv run python blog/build/core3.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

RNG = np.random.default_rng(0)
FIGS = Path("blog/figs")
MODELS = [("claude-fable-5-2", "Fable 5.2", "fable"), ("claude-opus-5-5", "Opus 5.5", "opus55"),
          ("claude-opus-5", "Opus 5", "opus5"), ("claude-opus-4-8", "Opus 4.8", "opus48"),
          ("claude-opus-4-7", "Opus 4.7", "opus47"), ("gpt-6.2-astra", "GPT-6.2 Astra", "astra"),
          ("gpt-6.2-sol", "GPT-6.2 Sol", "gpt"), ("gemini-4-carbon-or", "Gemini 4 Carbon", "carbon"),
          ("gemini-4-neon-or", "Gemini 4 Neon", "neon"), ("muse-spark-1.3", "Muse Spark 1.3", "muse"),
          ("kimi-k3p1-pro", "Kimi K3.1 Pro", "kimi"), ("deepseek-v4p1-flash", "DeepSeek V4.1 Flash", "kimi"),
          ("qwen3p8-2p4t-a95b", "Qwen 3.8", "kimi"), ("minimax-m3", "MiniMax M3", "kimi"),
          ("nemotron-3-ultra-nvfp4", "Nemotron 3 Ultra", "kimi")]  # open-weight in one colour; GLM 5.3 was stopped (appendix)


def ci(g: pd.DataFrame, col: str = "psi", n: int = 2000) -> list:
    groups = [v[col].to_numpy(float) for _, v in g.groupby("pdb")]
    est = np.median(np.concatenate(groups))
    boot = [np.median(np.concatenate([groups[i] for i in RNG.integers(0, len(groups), len(groups))])) for _ in range(n)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return [round(float(est), 1), round(float(lo), 1), round(float(hi), 1)]


def load(path: str) -> pd.DataFrame:
    d = pd.read_csv(path, sep="\t")
    d["psi"] = d.psi_err.fillna(180.0)
    return d


a, o = load("results/a/scored.tsv"), load("results/a_orig/scored.tsv")
common = set(map(tuple, o[["pdb", "k"]].drop_duplicates().to_numpy()))
assert common == set(map(tuple, a[a.fmt == "table_o"][["pdb", "k"]].drop_duplicates().to_numpy()))
a71 = a[[(p, k) in common for p, k in zip(a.pdb, a.k)]]
base = a.drop_duplicates(["pdb", "k"])
base71 = a71.drop_duplicates(["pdb", "k"])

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
  const L = narrow ? 150 : D.left, gap = 28, top = 44, rh = D.rowh, H0 = top + D.rows.length * rh + 30, H = narrow ? H0 * cols.length : H0;
  const pw = narrow ? W - L - 10 : (W - L - gap * (cols.length - 1) - 10) / cols.length;
  svg.setAttribute("viewBox", `0 0 ${{W}} ${{H}}`); svg.setAttribute("height", H);
  const labels = g => D.rows.forEach((r, i) => {{
    const y = top + i * rh + rh / 2;
    if (r.sep) el("line", {{ x1: 0, x2: W, y1: y - rh / 2, y2: y - rh / 2, stroke: css("line") }}, g);
    el("text", {{ x: L - 10, y: y + 4, "text-anchor": "end", "font-size": 13, fill: css("ink"), "font-weight": r.bold ? 600 : 400 }}, g).textContent = r.label;
  }});
  cols.forEach((c, j) => {{
    const g = narrow ? el("g", {{ transform: `translate(0,${{j * H0}})` }}, svg) : svg;
    if (narrow || !j) labels(g);
    const x0 = narrow ? L : L + j * (pw + gap), X = v => x0 + Math.min(v, D.xmax) / D.xmax * pw;
    el("text", {{ x: x0, y: 14, "font-size": 13, "font-weight": 600, fill: css("ink") }}, g).textContent = c.title;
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
        el("text", {{ x: e - 13, y: y + 4, "text-anchor": "end", "font-size": 12, fill: css("muted") }}, g).textContent = v[0] + "° →";
      }} else {{
        el("circle", {{ cx: X(v[0]), cy: y, r: 5.5, fill: col, opacity: op }}, g);
        const right = v[2] < D.xmax * 0.8;
        el("text", {{ x: right ? X(v[2]) + 6 : X(v[1]) - 6, y: y + 4, "text-anchor": right ? "start" : "end", "font-size": 12, fill: css("muted") }}, g).textContent = v[0] + "°";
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


# psi_pdb: every model, PDB, all and new proteins; rows ordered by error on all proteins
rows = []
for m, name, var in MODELS:
    s = a[(a.model == m) & (a.fmt == "pdb")]
    rows.append({"label": name, "color": var, "vals": [ci(s), ci(s[s.tier == "recent"])]})
rows.sort(key=lambda r: r["vals"][0][0])
for r in rows[:2]:
    r["bold"] = True
nb, nn = base.pdb.nunique(), base[base.tier == "recent"].pdb.nunique()
write("psi_pdb",
      "<span><b>Only Fable 5.2 and Opus 5.5 clearly beat the fragment baseline</b></span><span>Error in the next residue's ψ angle, lower is better</span>",
      f"Every structure rotated and shifted at random. Median error over all cuts, with a 95% interval over proteins. Panels: all {nb} proteins, and the {nn} released "
      "after every model's training. Dashed: the fragment baseline, copying the most similar stretches of known proteins. Faded: not clearly better "
      "than that baseline (the interval reaches it). Arrows: beyond 30°, value given. Blue-gray: open-weight models.",
      {"cols": [{"title": f"All {nb} proteins", "base": ci(base, "knn_psi_err")},
                {"title": f"{nn} new proteins", "base": ci(base[base.tier == "recent"], "knn_psi_err")}],
       "rows": rows, "left": 150, "rowh": 26, "xmax": 30, "ticks": [0, 5, 10, 15, 20, 25, 30]})

# asfiled: same 71 proteins, PDB, as filed vs turned
rows = []
for m, name, var in MODELS:
    so, st = o[o.model == m], a71[(a71.model == m) & (a71.fmt == "pdb")]
    if not len(so):
        continue
    rows.append({"label": name, "color": var, "vals": [ci(so), ci(st)]})
rows.sort(key=lambda r: r["vals"][1][0])
for r in rows[:2]:
    r["bold"] = True
b71 = ci(base71, "knn_psi_err")
write("asfiled",
      "<span><b>Same proteins, same PDB format</b></span><span>Error in the next residue's ψ angle, lower is better</span>",
      f"The same {base71.pdb.nunique()} proteins and cuts, as filed in the PDB and rotated and shifted at random. "
      "If a model had memorized the files, the as-filed panel would be better. Dashed: the fragment baseline; faded: not clearly better than it. Arrows: beyond 30°, value given.",
      {"cols": [{"title": "As filed", "base": b71}, {"title": "Rotated at random", "base": b71}],
       "rows": rows, "left": 130, "rowh": 26, "xmax": 30, "ticks": [0, 5, 10, 15, 20, 25, 30]})

for f in ("psi_pdb", "asfiled"):
    print("wrote", FIGS / f"{f}.html")
