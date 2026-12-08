"""Docking quality tiers by contacts given -> figures/fig_dock_tiers.{png,pdf}. Free.

Top row: share of placements acceptable (DockQ >= 0.23); bottom row: medium (>= 0.49). One panel per
model, one line per format, x = contact pairs given (0, 1, 2, 4). Grey (top row only): the
contacts-only solver (results/dock/hint_solver.tsv). No placement reached high (>= 0.80).

    uv run python scripts/figures/fig_dock_tiers.py
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from structure_probe.figstyle import GREY, INK, MUTED, save

d = pd.read_csv("results/dock/scored.tsv", sep="\t")
d = d[d.level > 1]
base = pd.read_csv("results/dock/hint_solver.tsv", sep="\t").groupby("hints_n").acceptable.mean()
MODELS = [("claude-fable-5-2", "Claude Fable 5.2"), ("gpt-6.2-sol", "GPT-6.2 Sol"), ("muse-spark-1.3", "Muse Spark 1.3"),
          ("claude-opus-5-5", "Claude Opus 5.5")]
FMT = [("scene", "Scene (vectors)", "#0072B2"), ("usd_tree", "USD (Euler angles)", "#E69F00"),
       ("blender", "Blender (Euler angles)", "#CC79A7"), ("pdb", "PDB (all coordinates)", "#000000")]
TIERS = [(0.23, "acceptable\n(DockQ >= 0.23)"), (0.49, "medium\n(DockQ >= 0.49)")]
X = [0, 1, 2, 4]
fig, axes = plt.subplots(2, 4, figsize=(7.2, 4.4), sharey=True, sharex=True)
for r, (lo, ylab) in enumerate(TIERS):
    for c, (m, title) in enumerate(MODELS):
        ax = axes[r, c]
        if r == 0:
            ax.plot(X, [0] + [base.loc[n] for n in X[1:]], color=GREY, ls="--", lw=1, marker="s", ms=3, label="contacts only (solver)")
            ax.set_title(title, fontsize=7, color=INK)
        for f, label, col in FMT:
            v = d[(d.model == m) & (d.fmt == f)].groupby("hints_n").dockq.apply(lambda q: (q >= lo).mean()).reindex(X)
            ax.plot(X, v.values, color=col, lw=1.3, marker="o", ms=3.5, label=label)
        ax.set_xticks(X)
        ax.set_ylim(0, 1)
        ax.grid(axis="y", color="#ECEEF2", lw=0.5)
        if r == 1:
            ax.set_xlabel("contact pairs given", fontsize=6.5)
    axes[r, 0].set_ylabel(f"placements {ylab}", fontsize=6.5)
axes[0, 0].set_yticks(np.arange(0, 1.01, 0.25), [f"{int(v * 100)}%" for v in np.arange(0, 1.01, 0.25)])
axes[0, -1].legend(fontsize=5.2, loc="upper left", frameon=False)
fig.text(0.0, 1.01, "More contacts lift every model; only the scene format turns them into many medium-quality placements",
         fontsize=8.5, fontweight="bold", color=INK, ha="left")
fig.text(0.0, -0.05, "44 dimers released after the cutoff, neither chain with an earlier PDB relative at 50%; chain B moved away and put back "
         "with 0, 1, 2 or 4 contact pairs given. Effort low; no tools.\nNo placement reached high quality (DockQ >= 0.80; best 0.797). "
         "Solver shown for acceptable only: it minimises contact violations and clashes from 100 random orientations.",
         fontsize=5.8, color=MUTED, ha="left")
fig.tight_layout()
save(fig, "fig_dock_tiers")
print(d.assign(acc=d.dockq >= 0.23, med=d.dockq >= 0.49).groupby(["model", "fmt", "hints_n"])[["acc", "med"]].mean().round(2).unstack().to_string())
