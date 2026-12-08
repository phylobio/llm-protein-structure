"""Docking memory control: famous, obscure and new dimers -> figures/fig_dock_old.{png,pdf}. Free.

Top: share of placements acceptable (DockQ >= 0.23) with no contacts given. Bottom: interface F1
(level 1), with the reference of naming every residue (grey). One panel per model; x = tier
(famous: docking-benchmark classics and heavily studied dimers released before 2010; obscure:
released 2018-2021, published once; new: released after the cutoff, no earlier relative).

    uv run python scripts/analysis/score_dock.py results/dock_old
    uv run python scripts/figures/fig_dock_old.py
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from structure_probe.figstyle import GREY, INK, MUTED, save

o = pd.read_csv("results/dock_old/scored.tsv", sep="\t")
n = pd.read_csv("results/dock/scored.tsv", sep="\t").assign(tier="new")
p = pd.read_csv("results/dock_pose/scored.tsv", sep="\t").assign(tier="new")
d = pd.concat([o, n[n.fmt.isin(["pdb", "scene"])], p[p.fmt.isin(["pdb_pose", "scene_pose"])]])
MODELS = [("claude-fable-5-2", "Claude Fable 5.2"), ("gpt-6.2-sol", "GPT-6.2 Sol"), ("muse-spark-1.3", "Muse Spark 1.3"),
          ("claude-opus-5-5", "Claude Opus 5.5")]
LINES = [("scene", "Scene, own output", "#0072B2", "-"), ("pdb", "PDB, own output", "#000000", "-"),
         ("scene_pose", "Scene in, R and t out", "#0072B2", "--"), ("pdb_pose", "PDB in, R and t out", "#000000", "--")]
TIERS = ["famous", "obscure", "new"]
X = np.arange(3)
fig, axes = plt.subplots(2, 4, figsize=(7.2, 4.2), sharex=True)
for c, (m, title) in enumerate(MODELS):
    ax = axes[0, c]
    for f, label, col, ls in LINES:
        g = d[(d.model == m) & (d.fmt == f) & (d.hints_n == 0)]
        v = g.groupby("tier").dockq.apply(lambda q: (q >= 0.23).mean()).reindex(TIERS)
        ax.plot(X, v.values, color=col, ls=ls, lw=1.3, marker="o" if ls == "-" else "s", ms=3.2,
                mfc=col if ls == "-" else "white", label=label)
    ax.set_ylim(0, 0.6)
    ax.set_title(title, fontsize=7, color=INK)
    ax = axes[1, c]
    for f, label, col, ls in LINES[:2]:
        g = d[(d.model == m) & (d.fmt == f) & (d.level == 1)]
        ax.plot(X, g.groupby("tier").f1.mean().reindex(TIERS).values, color=col, lw=1.3, marker="o", ms=3.2, label=label)
    ref = d[d.level == 1].groupby("tier").f1_all.mean().reindex(TIERS)
    ax.plot(X, ref.values, color=GREY, ls=":", lw=1, label="naming every residue")
    ax.set_ylim(0, 0.6)
    ax.set_xticks(X, TIERS, fontsize=6.5)
    if m == "gpt-6.2-sol":
        ax.text(1, 0.3, "declined the\ninterface question", ha="center", fontsize=5.5, color=MUTED)
for r in range(2):
    for ax in axes[r]:
        ax.grid(axis="y", color="#ECEEF2", lw=0.5)
        ax.tick_params(axis="y", labelsize=6)
    for ax in axes[r, 1:]:
        ax.set_yticklabels([])
axes[0, 0].set_yticks([0, 0.2, 0.4, 0.6], ["0%", "20%", "40%", "60%"])
axes[0, 0].set_ylabel("acceptable with\nno contacts given", fontsize=6.5)
axes[1, 0].set_ylabel("interface residues named\n(F1)", fontsize=6.5)
axes[0, 0].legend(fontsize=5.2, loc="upper right", frameon=False)
axes[1, 0].legend(fontsize=5.2, loc="upper right", frameon=False)
fig.text(0.0, 1.01, "Fable docks some famous dimers with no hints at all; obscure ones look like new ones",
         fontsize=8.5, fontweight="bold", color=INK, ha="left")
fig.text(0.0, -0.05, "20 famous dimers (docking-benchmark classics such as trypsin-BPTI, plus heavily studied ones such as HIV protease), "
         "20 obscure (released 2018-2021, in at most 2 PDB entries),\n44 new (released after the cutoff). Effort low, no tools. "
         "About 20 per tier: a difference of 10 points is within noise.", fontsize=5.6, color=MUTED, ha="left")
fig.tight_layout()
save(fig, "fig_dock_old")
