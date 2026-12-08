"""Docking errors directly -> figures/fig_dock_rmsd.{png,pdf}. Free.

Median C-alpha RMSD of chain B from where it belongs (A fixed, no superposition), by contact pairs
given; one panel per model, one line per format. A reply with no placement counts as the worst
(infinite) error, which a median tolerates. Dotted line: B left where it was given.

    uv run python scripts/figures/fig_dock_rmsd.py
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from structure_probe.figstyle import GREY, INK, MUTED, save

d = pd.read_csv("results/dock/scored.tsv", sep="\t")
d = d[d.level > 1].copy()
d["lrms"] = d.lrms.where(d.placed.astype(bool), np.inf)
left = d.drop_duplicates("pdb").dockq_left  # not used for the line; the given pose's RMSD is computed below
MODELS = [("claude-fable-5-2", "Claude Fable 5.2"), ("gpt-6.2-sol", "GPT-6.2 Sol"), ("muse-spark-1.3", "Muse Spark 1.3"),
          ("claude-opus-5-5", "Claude Opus 5.5")]
FMT = [("scene", "Scene (vectors)", "#0072B2"), ("usd_tree", "USD (Euler angles)", "#E69F00"),
       ("blender", "Blender (Euler angles)", "#CC79A7"), ("pdb", "PDB (all coordinates)", "#000000")]
X = [0, 1, 2, 4]

import sys  # noqa: E402

sys.path.insert(0, "scripts/probe")
from run_dock import complexes  # noqa: E402

given = np.median([np.sqrt(((b[:, 1] - bt[:, 1]) ** 2).sum(1).mean()) for _, _, a, _, b, bt, _ in complexes(pilot=False)])

fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.6), sharey=True)
for ax, (m, title) in zip(axes, MODELS):
    ax.axhline(given, color=GREY, ls=":", lw=1, label=f"B left where given ({given:.0f} A)")
    for f, label, c in FMT:
        med = d[(d.model == m) & (d.fmt == f)].groupby("hints_n").lrms.median().reindex(X)
        ax.plot(X, med.values, color=c, lw=1.3, marker="o", ms=3.5, label=label)
    ax.set_title(title, fontsize=7, color=INK)
    ax.set_xticks(X)
    ax.set_ylim(0, 60)
    ax.set_xlabel("contact pairs given", fontsize=6.5)
    ax.grid(axis="y", color="#ECEEF2", lw=0.5)
axes[0].set_ylabel("median RMSD of chain B (A)", fontsize=6.5)
axes[-1].legend(fontsize=5.5, loc="upper right", frameon=False)
fig.text(0.0, 1.02, "How far chain B ends up from where it belongs: errors fall with contacts given, least in the scene format",
         fontsize=8.5, fontweight="bold", color=INK, ha="left")
fig.text(0.0, -0.1, "44 dimers released after the cutoff; C-alpha RMSD of chain B against its true place, chain A fixed. "
         "Median over complexes; no placement read = worst. Lower is better.", fontsize=5.8, color=MUTED, ha="left")
fig.tight_layout()
save(fig, "fig_dock_rmsd")
print(d.pivot_table(index=["model", "fmt"], columns="hints_n", values="lrms", aggfunc="median").round(1).to_string())
print("given pose median RMSD", round(given, 1))
