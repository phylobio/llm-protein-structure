"""Pilot, experiment A by tier -> results/fig_pilot_a_tiers.png. Free.

    uv run python scripts/analysis/fig_pilot_tiers.py
"""

import matplotlib.pyplot as plt
import pandas as pd

a = pd.read_csv("results/a_pilot/scored.tsv", sep="\t")
MODELS = ["claude-opus-4-7", "claude-opus-5", "claude-opus-5-5", "claude-fable-5-2", "gpt-6.2-sol", "gemini-4-carbon-or", "kimi-k3p1-pro"]
MODEL_LABEL = {"claude-opus-4-7": "Opus 4.7", "claude-opus-5": "Opus 5", "claude-opus-5-5": "Opus 5.5", "claude-fable-5-2": "Fable 5.2",
               "gpt-6.2-sol": "GPT-6.2", "gemini-4-carbon-or": "Gemini 4", "kimi-k3p1-pro": "Kimi K3.1"}
FMT = ["pdb", "cif", "table_o", "table", "angles"]
FMT_LABEL = {"pdb": "PDB", "cif": "mmCIF", "table_o": "coordinate table with O", "table": "coordinate table", "angles": "angle table"}
FMT_COL = {"pdb": "#b35806", "cif": "#f1a340", "table_o": "#998ec3", "table": "#542788", "angles": "#7f7f7f"}
TIERS = [("famous", "Famous proteins (4 per bar)"), ("old", "Obscure, released 2018-21 (8 per bar)"),
         ("recent", "New, released after the models' cutoff (8 per bar)")]

fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
w = 0.16
for ax, (t, title) in zip(axes, TIERS):
    d = a[a.tier == t]
    for j, f in enumerate(FMT):
        med = d[d.fmt == f].groupby("model").psi_err.median().reindex(MODELS)
        ax.bar([i + (j - 2) * w for i in range(len(MODELS))], med, w, color=FMT_COL[f], label=FMT_LABEL[f])
    base = d.base_psi_err.median()
    ax.axhline(base, color="k", ls="--", lw=1)
    ax.text(len(MODELS) - 0.5, base + 3, f"baseline: copy previous angles ({base:.0f} deg)", ha="right", fontsize=8)
    ax.set_title(title, loc="left", fontsize=10)
    ax.set_ylabel("median psi error (deg)")
    ax.set_ylim(0, 150)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].legend(frameon=False, fontsize=8, ncol=5, loc="upper left")
axes[-1].set_xticks(range(len(MODELS)), [MODEL_LABEL[m] for m in MODELS])
fig.suptitle("Pilot, experiment A: error predicting the next residue, by how well known the protein is (lower is better)", fontsize=11)
fig.tight_layout()
fig.savefig("results/fig_pilot_a_tiers.png", dpi=130)
