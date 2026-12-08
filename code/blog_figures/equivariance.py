"""Data for blog/figs/equivariance.html from results/equivariance/. Free, no API calls.

Rewrites the JSON literal between /*DATA*/ and /*END*/ in the fragment:
- paired: per model, the median over proteins of the per-protein difference rotated - same file and
  text edited - same file (spread), and error of one answer - error of the mean of 8, with 95% bootstrap
  intervals (the figure's bottom panel);
- summary: per model and condition, the median over proteins of the spread of 8 psi predictions and
  of the error (one answer, and the mean of 8), with 95% bootstrap intervals, exactly as
  scripts/figures/fig_equivariance.py computes them from results/equivariance/scored.tsv;
- example: one protein whose spreads are typical, with its 8 predicted psi angles per condition
  (rotated ones mapped back to the deposited frame), relative to the true psi, as
  scripts/analysis/score_equivariance.py computes them.

    uv run python blog/build/equivariance.py
"""

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from structure_probe import formats, probe
from structure_probe.structure import dihedral

sys.path.insert(0, "scripts/probe")
from run_equivariance import PER_TIER, cut, motion  # noqa: E402

FRAG = Path("blog/figs/equivariance.html")
MODELS = ["claude-fable-5-2", "claude-opus-5-5"]
CONDS = ["orig", "text", "rot"]
# Same order of bootstrap draws as fig_equivariance.py, so the intervals match it.
ROWS = [("orig", "spread_psi"), ("text", "spread_psi"), ("rot", "spread_psi"), ("orig", "acc_psi"), ("orig", "mean_psi")]

d = pd.read_csv("results/equivariance/scored.tsv", sep="\t")
rng = np.random.default_rng(0)


def boot(v):
    v = np.asarray(v.dropna())
    m = [np.median(rng.choice(v, len(v))) for _ in range(2000)]
    lo, hi = np.percentile(m, [2.5, 97.5])
    return [round(float(np.median(v)), 2), round(float(lo), 2), round(float(hi), 2)]


summary = {}
for m in MODELS:
    summary[m] = {f"{c}_{col}": boot(d[(d.model == m) & (d.cond == c)][col]) for c, col in ROWS}
# Paired within protein: change in spread from the same file, and the error lost by averaging 8 answers.
# Own generator (seed 0), drawn in this order, so the intervals do not depend on the ones above.
rng = np.random.default_rng(0)
paired = {}
for m in MODELS:
    w = d[d.model == m].pivot(index="pdb", columns="cond", values=["spread_psi", "acc_psi", "mean_psi"])
    paired[m] = {"rot_minus_orig": boot(w["spread_psi"].rot - w["spread_psi"].orig),
                 "text_minus_orig": boot(w["spread_psi"].text - w["spread_psi"].orig),
                 "one_minus_mean": boot(w["acc_psi"].orig - w["mean_psi"].orig)}
n_prot = int(d.pdb.nunique())
n_rep = int(d.n.max())
assert (d.n == n_rep).all(), "some protein has fewer than 8 parsed predictions"

# Typical protein: spreads closest to the medians, in log ratio, over both models and conditions.
med = d.groupby(["model", "cond"]).spread_psi.median()
sp = d.set_index(["model", "cond", "pdb"]).spread_psi
score = {p: sum(abs(np.log((sp[m, c, p] + 0.5) / (med[m, c] + 0.5))) for m in MODELS for c in CONDS) for p in d.pdb.unique()}
ranked = sorted(score, key=score.get)
if "--list" in sys.argv:
    for p in ranked[:10]:
        print(p, round(score[p], 2), {m: [round(sp[m, c, p], 2) for c in CONDS] for m in MODELS})
pdb = ranked[0]

# Its predictions, as in score_equivariance.py.
s = next(s for s in probe.chosen(PER_TIER) if s.pdb == pdb)
ch = probe.chain_of(s)
k = cut(ch, pdb)
n0, ca0, c0 = ch.xyz[k - 1, :3]
true_psi = dihedral(n0, ca0, c0, ch.xyz[k, 0])
psi = {m: {c: [None] * n_rep for c in CONDS} for m in MODELS}
for m in MODELS:
    for r in map(json.loads, open(f"results/equivariance/{m}.jsonl")):
        if r["pdb"] != pdb or "error" in r:
            continue
        x = formats.parse(r["text"], "pdb", ch.xyz, k)[0]
        if r["cond"] == "rot":
            R, t = motion(pdb, r["rep"])
            x = (x - t) @ R + ch.xyz[:, 1].mean(0)
        psi[m][r["cond"]][r["rep"]] = round(float((dihedral(n0, ca0, c0, x[0]) - true_psi + 180) % 360 - 180), 2)

example = {"pdb": pdb, "tier": s.tier, "k": int(k), "true_psi": round(float(true_psi), 1), "psi": psi,
           "spread": {m: {c: round(float(sp[m, c, pdb]), 2) for c in CONDS} for m in MODELS}}
data = {"n_prot": n_prot, "n_rep": n_rep, "summary": summary, "paired": paired, "example": example}
blob = json.dumps(data, separators=(",", ":"))
html = FRAG.read_text()
html, n = re.subn(r"/\*DATA\*/.*?/\*END\*/", lambda _: f"/*DATA*/{blob}/*END*/", html, flags=re.S)
assert n == 1, "fragment has no /*DATA*/.../*END*/ slot"
FRAG.write_text(html)
print(json.dumps(data, indent=1))
