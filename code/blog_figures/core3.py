"""Three small dot charts for sections 1 and 2 of the post. Free.

  psi_pdb       next-residue psi error in PDB, every model, all and new proteins, with the baseline
  asfiled       the same 71 proteins in PDB, as filed (results/a_orig) and rotated at random (results/a)

Estimates follow build/psi.py: an unread reply counts as 180 degrees, the median over all cuts, a 95%
bootstrap over proteins.

    uv run python blog/build/core3.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
from dotchart import write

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
