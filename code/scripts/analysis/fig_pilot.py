"""Pilot figure -> results/fig_pilot.png. Free.
A: next-residue psi error by model and format, on obscure and new structures, against the
copy-previous-angles baseline. B: Claude Opus 5.5, residues continued within 2 A, by condition and tier.

    uv run python scripts/analysis/fig_pilot.py
"""

import matplotlib.pyplot as plt
import pandas as pd

a = pd.read_csv("results/a_pilot/scored.tsv", sep="\t")
b = pd.read_csv("results/b_pilot/scored.tsv", sep="\t")
a = a[a.tier.isin(["old", "recent"])]
MODELS = ["claude-opus-4-7", "claude-opus-5", "claude-opus-5-5", "claude-fable-5-2", "gpt-6.2-sol", "gemini-4-carbon-or", "kimi-k3p1-pro"]
MODEL_LABEL = {"claude-opus-4-7": "Opus 4.7", "claude-opus-5": "Opus 5", "claude-opus-5-5": "Opus 5.5", "claude-fable-5-2": "Fable 5.2",
               "gpt-6.2-sol": "GPT-6.2 Sol", "gemini-4-carbon-or": "Gemini 4 Carbon", "kimi-k3p1-pro": "Kimi K3.1 Pro"}
FMT = ["pdb", "cif", "table_o", "table", "angles"]
FMT_LABEL = {"pdb": "PDB", "cif": "mmCIF", "table_o": "coordinate table with O", "table": "coordinate table", "angles": "angle table"}
FMT_COL = {"pdb": "#b35806", "cif": "#f1a340", "table_o": "#998ec3", "table": "#542788", "angles": "#7f7f7f"}

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.2), gridspec_kw={"width_ratios": [1.6, 1]})
w = 0.16
for j, f in enumerate(FMT):
    med = a[a.fmt == f].groupby("model").psi_err.median().reindex(MODELS)
    ax1.bar([i + (j - 2) * w for i in range(len(MODELS))], med, w, color=FMT_COL[f], label=FMT_LABEL[f])
base = a.base_psi_err.median()
ax1.axhline(base, color="k", ls="--", lw=1)
ax1.text(len(MODELS) - 0.5, base + 2, f"baseline: copy the previous residue's angles ({base:.0f} deg)", ha="right", fontsize=8)
ax1.set_xticks(range(len(MODELS)), [MODEL_LABEL[m] for m in MODELS])
ax1.set_ylabel("median psi error at the cut (degrees)")
ax1.set_title("A. Predict the next residue (obscure and new proteins, 16 per bar): lower is better", loc="left", fontsize=10)
ax1.legend(frameon=False, fontsize=8, ncol=5, loc="upper left")
ax1.set_ylim(0, 140)

TIERS = ["famous", "old", "recent"]
TIER_LABEL = {"famous": "famous (6)", "old": "obscure, 2018-21 (4)", "recent": "new, after cutoff (4)"}
TIER_COL = {"famous": "#b35806", "old": "#f1a340", "recent": "#998ec3"}
conds = ["file_pdb:orig", "file_pdb:moved", "file_cif:orig", "file_cif:moved", "table:orig", "table:moved", "angles:orig"]
labels = ["PDB\nas filed", "PDB\nrotated", "mmCIF\nas filed", "mmCIF\nrotated", "coord table\nas filed", "coord table\nrotated", "angle\ntable"]
w = 0.26
for j, t in enumerate(TIERS):
    d = b[b.tier == t].groupby("cond").run_2A.mean().reindex(conds)
    ax2.bar([i + (j - 1) * w for i in range(len(conds))], d, w, color=TIER_COL[t], label=TIER_LABEL[t])
ax2.set_xticks(range(len(conds)), labels, fontsize=8)
ax2.set_ylabel("residues continued with C-alpha within 2 A")
ax2.set_title("B. Continue 30 residues, Claude Opus 5.5: higher = recalled", loc="left", fontsize=10)
ax2.legend(frameon=False, fontsize=8)
for ax in (ax1, ax2):
    ax.spines[["top", "right"]].set_visible(False)
fig.suptitle("Pilot: can LLMs continue a protein backbone? (effort low, no examples, structures rotated unless 'as filed')", fontsize=11)
fig.tight_layout()
fig.savefig("results/fig_pilot.png", dpi=150)
