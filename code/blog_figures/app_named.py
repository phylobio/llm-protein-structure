"""blog/figs/app_named.html: next residue with and without the next amino acid named in the prompt. Free.

PDB, every structure rotated, the obscure and new proteins (81; 243 cuts); results/a (the prompt names no amino acid)
against results/a_named (the same cases, the prompt adds "which is GLU" and so on), every model run in both. An unread
reply counts as 180 degrees; median over cuts, 95% bootstrap over proteins, as build/core3.py. The fragment baseline
against the same baseline searching only stretches followed by the named amino acid (knn_named_psi_err).

    uv run python blog/build/app_named.py
"""


import numpy as np
import pandas as pd
from dotchart import write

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
rows.sort(key=lambda r: r["plain"][0])
for r in rows:
    print(f'{r["label"]:20s} {r["plain"]} -> {r["named"]}')
b0, b1 = ci(base, "knn_psi_err"), ci(base, "knn_named_psi_err")
print("baseline", b0, "->", b1)
write("app_named",
      "<span><b>Told the next amino acid, no model clearly improves</b></span><span>Error in the next residue's ψ angle, lower is better</span>",
      f"The same {len(base)} cuts of the {base.pdb.nunique()} obscure and new proteins, PDB, every structure rotated, with the prompt "
      "naming no amino acid and naming the next one (“…then write residue <i>k</i>+1, which is GLU”). Median with a 95% interval over "
      "proteins. Dashed: the fragment baseline, which in the right panel searches only stretches followed by the named amino acid. "
      "Faded: not clearly better than the baseline. Arrows: beyond 30°, value given.",
      {"cols": [{"title": "Not told", "base": b0}, {"title": "Told the next amino acid", "base": b1}],
       "rows": [{"label": r["label"], "color": r["color"], "vals": [r["plain"], r["named"]], "bold": i < 2} for i, r in enumerate(rows)],
       "left": 150, "rowh": 26, "xmax": 30, "ticks": [0, 5, 10, 15, 20, 25, 30]})
