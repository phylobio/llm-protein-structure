"""Data for blog/figs/app_continue.html: continue a backbone for 30 residues from its first 20 (experiment B,
results/b; GPT-6.2 Sol from results/b_guess, the best-guess prompt, as scripts/figures/fig_b.py does), the structure
rotated at random, in PDB, mmCIF and the coordinate table: residues in a row from the cut with C-alpha within 2 A of
the truth. Free.

Definitions follow scripts/figures/fig_b.py and chart_data.py: the mean over proteins (one reply each) with a 95%
bootstrap interval over proteins; for all proteins and per group (famous, obscure, new).

    uv run python blog/build/app_continue.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

RNG = np.random.default_rng(0)
FIG = Path("blog/figs/app_continue.html")
MODELS = [("claude-fable-5-2", "Fable 5.2", "fable"), ("claude-opus-5-5", "Opus 5.5", "opus55"), ("gpt-6.2-sol+guess", "GPT-6.2 Sol*", "gpt"),
          ("gemini-4-carbon-or", "Gemini 4 Carbon", "carbon"), ("muse-spark-1.3", "Muse Spark 1.3", "muse")]
CONDS = [("file_pdb:moved", "PDB"), ("file_cif:moved", "mmCIF"), ("table:moved", "Coordinate table")]
SCOPES = [("all", None, "all"), ("famous", "famous", "well-known"), ("old", "old", "obscure"), ("recent", "recent", "new")]


def mean_ci(v: pd.DataFrame, n: int = 2000) -> list:
    groups = [g.run_2A.to_numpy(float) for _, g in v.groupby("pdb")]
    boot = [np.concatenate([groups[i] for i in RNG.integers(0, len(groups), len(groups))]).mean() for _ in range(n)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return [round(float(np.concatenate(groups).mean()), 1), round(float(lo), 1), round(float(hi), 1),
            float(np.median(np.concatenate(groups)))]


b = pd.read_csv("results/b/scored.tsv", sep="\t")
g = pd.read_csv("results/b_guess/scored.tsv", sep="\t")
plain_gpt = {c: float(b[(b.model == "gpt-6.2-sol") & (b.cond == c)].run_2A.mean()) for c, _ in CONDS}
b = pd.concat([b[b.model != "gpt-6.2-sol"], g.assign(model=g.model + "+guess")])
prot = b.drop_duplicates("pdb")
data = {"conds": CONDS, "scopes": [[k, lab, int(len(prot) if t is None else (prot.tier == t).sum())] for k, t, lab in SCOPES],
        "plain_gpt": plain_gpt, "models": []}
for m, name, var in MODELS:
    row = {"name": name, "var": var, "est": {}}
    for c, _ in CONDS:
        sel = b[(b.model == m) & (b.cond == c)]
        assert len(sel) == len(prot), (m, c, len(sel))
        for k, t, _ in SCOPES:
            row["est"][f"{c}|{k}"] = mean_ci(sel if t is None else sel[sel.tier == t])
    data["models"].append(row)

html = FIG.read_text()
start = html.find("const DATA = ")
end = html.find(";\n", start)
assert start > 0
FIG.write_text(html[:start] + "const DATA = " + json.dumps(data, separators=(",", ":")) + html[end:])
for r in data["models"]:
    print(f"{r['name']:16s}", "  ".join(f"{lab}: " + " ".join(str(r['est'][f'{c}|{k}'][0]) for k, _, _ in SCOPES) for c, lab in CONDS))
print("scopes", data["scopes"], "GPT plain prompt", plain_gpt)
