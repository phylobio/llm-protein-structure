"""Docking with contacts given -> figures/fig_dock_hints.{png,pdf}. Free.

Share of placements acceptable (C-alpha DockQ >= 0.23) by contact pairs given, one panel per model,
one line per format; grey: a constraint solver that only satisfies the given contacts without clashes
(results/dock/hint_solver.tsv). 44 dimers released after the cutoff, no earlier relative for either chain.

    uv run python scripts/analysis/score_dock.py results/dock && uv run python scripts/analysis/dock_hint_solver.py
    uv run python scripts/figures/fig_dock.py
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
       ("blender", "Blender (Euler angles)", "#CC79A7"), ("pdb", "PDB (all coordinates)", "#000000")]  # Okabe-Ito
X = [0, 1, 2, 4]
fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.5), sharey=True)
for ax, (m, title) in zip(axes, MODELS):
    ax.plot(X, [0] + [base.loc[n] for n in X[1:]], color=GREY, ls="--", lw=1, marker="s", ms=3, label="contacts only (solver)")
    for f, label, c in FMT:
        acc = d[(d.model == m) & (d.fmt == f)].groupby("hints_n").dockq.apply(lambda v: (v >= 0.23).mean()).reindex(X)
        ax.plot(X, acc.values, color=c, lw=1.3, marker="o", ms=3.5, label=label)
    ax.set_title(title, fontsize=7, color=INK)
    ax.set_xticks(X)
    ax.set_ylim(0, 1)
    ax.set_xlabel("contact pairs given", fontsize=6.5)
    ax.grid(axis="y", color="#ECEEF2", lw=0.5)
axes[0].set_yticks(np.arange(0, 1.01, 0.25), [f"{int(v * 100)}%" for v in np.arange(0, 1.01, 0.25)])
axes[0].set_ylabel("placements acceptable\n(DockQ >= 0.23)", fontsize=6.5)
axes[-1].legend(fontsize=5.5, loc="upper left", frameon=False)
fig.text(0.0, 1.02, "With four contacts, every model places chain B best in the scene format",
         fontsize=8.5, fontweight="bold", color=INK, ha="left")
fig.text(0.0, -0.12, "44 dimers released after the cutoff, neither chain with an earlier PDB relative at 50%; chain B turned and moved away, "
         "put back with 0, 1, 2 or 4 contact pairs given.\nSolver: from 100 random orientations, minimise contact violations and clashes; "
         "share of its clash-free solutions that are acceptable. Effort low; no tools.", fontsize=5.8, color=MUTED, ha="left")
fig.tight_layout()
save(fig, "fig_dock_hints")
