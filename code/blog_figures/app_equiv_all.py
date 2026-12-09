"""blog/figs/app_equiv_all.html and app_equiv_err.html: does each model's next residue rotate with the protein, and how
well does it continue the same files? Free.

results/equivariance/scored.tsv (scripts/analysis/score_equivariance.py): per protein (71, PDB), the spread of the 8 psi
answers (median pairwise difference) when the same file is sent 8 times and when the protein is rotated at random 8
times (answers rotated back). Per model, the median over proteins of rotated minus same file, with a 95% bootstrap
interval; text edited (serials and B-factors) minus same file as the reference. Fable 5.2 and Opus 5.5 take their
values from blog/figs/equivariance.html (build/equivariance.py), so they match the text; the others are bootstrapped
here (seed 0, per model). Muse Spark 1.3 is left out: its answers to the same file already differ by about 96 degrees.
The next-residue error is the median psi error of the answers to the file as filed, with a 95% bootstrap interval.

    uv run python blog/build/app_equiv_all.py
"""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from dotchart import write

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
        rot = [round(x, 1) for x in ref["paired"][m]["rot_minus_orig"]]
    else:
        rot = boot(w["spread_psi"].rot - w["spread_psi"].orig, np.random.default_rng(0))
    text = boot(w["spread_psi"].text - w["spread_psi"].orig, np.random.default_rng(0))
    err = boot(w["acc_psi"].orig, np.random.default_rng(0))
    rows.append({"label": name, "color": var, "vals": [rot, err], "bold": m in ("claude-fable-5-2", "claude-opus-5-5"), "text": text})
rows.sort(key=lambda r: r["vals"][0][0])
for r in rows:
    print(f'{r["label"]:20s} rotated {r["vals"][0]}  text {r["text"]}  error {r["vals"][1]}')
assert max(abs(r["text"][0]) for r in rows) < 3
common = {"left": 150, "rowh": 26, "xmax": 30, "ticks": [0, 5, 10, 15, 20, 25, 30]}
write("app_equiv_all",
      "<span><b>Fable's answer moves with the protein; open-weight models' answers depend on the frame</b></span>"
      "<span>Extra spread of ψ when rotated, degrees; near 0, the answer moves with the protein</span>",
      "Next residue, PDB, the first cut of each of 71 proteins, each sent 8 times as filed and rotated at random 8 times "
      "(answers rotated back): how much more the 8 answers differ when rotated, median over proteins with a 95% interval. "
      "Far from 0, the answer depends on the frame. Rewriting only the text (serial numbers, B-factors) changes this by less "
      "than 3° for every model. Gemini 4 Neon's answers to the same file already differ by about 15°; Muse Spark 1.3, whose "
      "answers differ by about 96°, is left out. Arrows: beyond 30°, value given.",
      {"cols": [{"title": "Extra spread when rotated"}], "rows": [{**{k: v for k, v in r.items() if k != "text"}, "vals": r["vals"][:1]} for r in rows],
       **common})
write("app_equiv_err",
      "<span><b>In the same order, the error mostly rises with the extra spread</b></span>"
      "<span>Error in the next residue's ψ angle, files as filed, lower is better</span>",
      "The same 71 proteins and answers as the extra spread, the files as filed; rows in that figure's order. "
      "Median over proteins with a 95% interval. Arrows: beyond 30°, value given.",
      {"cols": [{"title": "Next-residue error"}], "rows": [{**{k: v for k, v in r.items() if k != "text"}, "vals": r["vals"][1:]} for r in rows],
       **common})
