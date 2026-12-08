"""SE(3) equivariance of next-residue prediction -> figures/fig_equivariance.{png,pdf}. Free.

Per model: how far apart K = 8 predictions of the same residue land (psi, degrees) when the same file
is run again, when only its text changes, and when the structure is turned and moved (predictions
mapped back); against the error from the truth, for one run and for the mean of the 8.
Points: median over structures; bars: 95% bootstrap interval over structures.

    uv run python scripts/analysis/score_equivariance.py && uv run python scripts/figures/fig_equivariance.py
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from structure_probe.figstyle import CLAUDE, INK, MUTED, save

rng = np.random.default_rng(0)
d = pd.read_csv("results/equivariance/scored.tsv", sep="\t")
ROWS = [("orig", "spread_psi", "same file, run 8 times"), ("text", "spread_psi", "text changed, geometry not"),
        ("rot", "spread_psi", "turned and moved, mapped back"), (None, None, None),
        ("orig", "acc_psi", "error vs truth, one run"), ("orig", "mean_psi", "error vs truth, mean of 8 runs")]
MODELS = [("claude-fable-5-2", "Claude Fable 5.2"), ("claude-opus-5-5", "Claude Opus 5.5")]


def boot(v):
    v = np.asarray(v.dropna())
    m = [np.median(rng.choice(v, len(v))) for _ in range(2000)]
    return np.median(v), *np.percentile(m, [2.5, 97.5]), len(v)


fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.7), sharey=True)
for ax, (m, name) in zip(axes, MODELS):
    c = CLAUDE[name]
    for i, (cond, col, lab) in enumerate(ROWS):
        if cond is None:
            ax.axhline(i, color="#ECEEF2", lw=0.8)
            continue
        med, lo, hi, n = boot(d[(d.model == m) & (d.cond == cond)][col])
        spread = col == "spread_psi"
        ax.plot([lo, hi], [i, i], color=c, lw=2.2, alpha=0.7 if spread else 0.4, solid_capstyle="round")
        ax.plot(med, i, "o", color=c if spread else "white", mec=c, mew=1.5, ms=7 if cond == "rot" else 6, zorder=3)
        ax.text(hi + 0.25, i, f"{med:.1f}°", va="center", fontsize=7, fontweight="bold" if cond == "rot" else "normal",
                color=INK if spread else MUTED)
    ax.set_title(name, fontsize=8, color=INK)
    ax.set_xlim(0, 9.5)
    ax.set_xlabel("psi, degrees", fontsize=6.8)
    ax.grid(axis="x", color="#ECEEF2", lw=0.5)
    ax.set_axisbelow(True)
axes[0].set_yticks(range(len(ROWS)), [r[2] or "" for r in ROWS], fontsize=7)
axes[0].set_ylim(len(ROWS) - 0.5, -0.6)
for t, r in zip(axes[0].get_yticklabels(), ROWS):
    if r[0] == "rot":
        t.set_fontweight("bold")
axes[0].text(-0.02, 1.0, "spread of 8 predictions", transform=axes[0].transAxes, ha="right", va="bottom", fontsize=6.5, color=MUTED, fontweight="bold")
fig.text(0.5, 1.02, "Turning a structure moves Claude's answer no more than editing the file's text",
         ha="center", fontsize=8.5, fontweight="bold", color=INK)
n = int(d[d.cond == "rot"].pdb.nunique())
fig.text(0.5, -0.07, f"{n} proteins, 8 predictions of the next residue per condition; filled: spread between the 8 (median pairwise), "
         "open: error from the true structure.\nText changed: atom serials shifted and B-factors redrawn. Turned: 8 random rotations and "
         "translations, predictions mapped back. Points: median over proteins; bars: 95% bootstrap interval.",
         ha="center", fontsize=5.6, color=MUTED)
fig.tight_layout()
save(fig, "fig_equivariance")
print(d.groupby(["model", "cond"])[["spread_psi", "acc_psi", "mean_psi", "spread_ca"]].median().round(2).to_string())
