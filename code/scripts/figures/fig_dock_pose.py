"""Docking, native output vs the rigid move (R, t) -> figures/fig_dock_pose.{png,pdf}. Free.

Share of placements acceptable (top, DockQ >= 0.23) and medium (bottom, >= 0.49) by contact pairs
given; one panel per model. Solid: each format's own output (scene: chain B's new frame row; PDB:
chain B's C-alpha records rewritten). Dashed: the same input, the rigid move R, t as the output.

    uv run python scripts/analysis/score_dock.py results/dock && uv run python scripts/analysis/score_dock.py results/dock_pose
    uv run python scripts/figures/fig_dock_pose.py
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from structure_probe.figstyle import INK, MUTED, save

o = pd.read_csv("results/dock/scored.tsv", sep="\t")
p = pd.read_csv("results/dock_pose/scored.tsv", sep="\t")
d = pd.concat([o[o.level > 1].assign(out="native"), p.assign(out="rt", fmt=p.fmt.str.removesuffix("_pose"))])
MODELS = [("claude-fable-5-2", "Claude Fable 5.2"), ("gpt-6.2-sol", "GPT-6.2 Sol"), ("muse-spark-1.3", "Muse Spark 1.3"),
          ("claude-opus-5-5", "Claude Opus 5.5")]
LINES = [("scene", "native", "Scene, own output (one pose row)", "#0072B2", "-"),
         ("pdb", "native", "PDB, own output (all C-alphas rewritten)", "#000000", "-"),
         ("scene", "rt", "Scene in, R and t out", "#0072B2", "--"),
         ("pdb", "rt", "PDB in, R and t out", "#000000", "--")]
X = [0, 1, 2, 4]
fig, axes = plt.subplots(2, 4, figsize=(7.2, 4.4), sharey=True, sharex=True)
for r, (lo, ylab) in enumerate(((0.23, "acceptable\n(DockQ >= 0.23)"), (0.49, "medium\n(DockQ >= 0.49)"))):
    for c, (m, title) in enumerate(MODELS):
        ax = axes[r, c]
        for f, out, label, col, ls in LINES:
            g = d[(d.model == m) & (d.fmt == f) & (d.out == out)]
            v = g.groupby("hints_n").dockq.apply(lambda q: (q >= lo).mean()).reindex(X)
            ax.plot(X, v.values, color=col, ls=ls, lw=1.3, marker="o" if ls == "-" else "s", ms=3.2,
                    mfc=col if ls == "-" else "white", label=label)
        if r == 0:
            ax.set_title(title, fontsize=7, color=INK)
        else:
            ax.set_xlabel("contact pairs given", fontsize=6.5)
        ax.set_xticks(X)
        ax.set_ylim(0, 1)
        ax.grid(axis="y", color="#ECEEF2", lw=0.5)
    axes[r, 0].set_ylabel(f"placements {ylab}", fontsize=6.5)
axes[0, 0].set_yticks(np.arange(0, 1.01, 0.25), [f"{int(v * 100)}%" for v in np.arange(0, 1.01, 0.25)])
axes[1, 0].legend(fontsize=5.4, loc="upper left", frameon=False)
fig.text(0.0, 1.01, "Each format with its own output, the scene format wins; asked only for R and t, PDB catches up",
         fontsize=8.5, fontweight="bold", color=INK, ha="left")
fig.text(0.0, -0.05, "44 dimers released after the cutoff, no earlier PDB relative; chain B moved away and put back with 0-4 contact pairs given; "
         "effort low, no tools. A reply with no readable pose counts as a miss.\nR, t: chain B's atoms go from x to R x + t, written as one JSON "
         "object. No placement reached high quality (DockQ >= 0.80).", fontsize=5.6, color=MUTED, ha="left")
fig.tight_layout()
save(fig, "fig_dock_pose")
print(d[d.fmt.isin(["scene", "pdb"])].groupby(["model", "fmt", "out", "hints_n"]).dockq.apply(lambda q: (q >= 0.23).mean()).round(2).unstack().to_string())
