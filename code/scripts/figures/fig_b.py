"""Figure B in the blog's style -> figures/fig_b_continuation.{png,pdf}, figures/web/*.svg. Free.

Continue a backbone for 30 residues from its first 20. Rows: models; panels: how the structure is
written (whole PDB or mmCIF files as filed or rotated, the coordinate table as filed or rotated, the
angle table); points: famous (hollow circle), obscure (filled circle) and new proteins (diamond),
the mean number of residues continued with C-alpha within 2 A of the truth, with a 95% bootstrap
CI over proteins. GPT-6.2 Sol declined the plain prompt, so its row uses the best-guess prompt.

    uv run python scripts/analysis/score.py results/b && uv run python scripts/analysis/score.py results/b_guess
    uv run python scripts/figures/fig_b.py
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from structure_probe.figstyle import GRID, INK, MUTED, color, save

ROWS = [("claude-fable-5-2", "Claude Fable 5.2"), ("claude-opus-5-5", "Claude Opus 5.5"), ("gemini-4-carbon-or", "Gemini 4 Carbon"),
        ("gpt-6.2-sol+guess", "GPT-6.2 Sol *")]
CONDS = [("file_pdb:orig", "PDB file,\nas filed"), ("file_pdb:moved", "PDB file,\nrotated"), ("file_cif:orig", "mmCIF file,\nas filed"),
         ("file_cif:moved", "mmCIF file,\nrotated"), ("table:orig", "Coordinate table,\nas filed"),
         ("table:moved", "Coordinate table,\nrotated"), ("angles:orig", "Angle table")]
TIERS = [("famous", "famous proteins", "o", "none"), ("old", "obscure proteins (2018-21)", "o", "fill"),
         ("recent", "new proteins (after the cutoff)", "D", "fill")]
OFFSET = {"famous": -0.22, "old": 0.0, "recent": 0.22}
RNG = np.random.default_rng(0)


def mean_ci(g: pd.DataFrame, n: int = 2000) -> tuple[float, float, float]:
    groups = [v.run_2A.to_numpy(float) for _, v in g.groupby("pdb")]
    boot = [np.concatenate([groups[i] for i in RNG.integers(0, len(groups), len(groups))]).mean() for _ in range(n)]
    return float(np.concatenate(groups).mean()), *np.percentile(boot, [2.5, 97.5])


b = pd.read_csv("results/b/scored.tsv", sep="\t")
g = pd.read_csv("results/b_guess/scored.tsv", sep="\t")
b = pd.concat([b[b.model != "gpt-6.2-sol"], g.assign(model=g.model + "+guess")])
n_prot = b.drop_duplicates("pdb").groupby("tier").size()

fig, axes = plt.subplots(1, len(CONDS), figsize=(8.4, 2.6), sharey=True, sharex=True, gridspec_kw={"wspace": 0.12})
for ax, (c, title) in zip(axes, CONDS):
    for y, (m, label) in enumerate(ROWS):
        col = color(label.rstrip(" *"))
        if label.startswith("Claude Fable 5.2") or label.startswith("Claude Opus 5.5"):
            ax.axhspan(y - 0.45, y + 0.45, color="#FBEFEA", zorder=0, lw=0)
        for t, _, marker, fill in TIERS:
            est, lo, hi = mean_ci(b[(b.model == m) & (b.cond == c) & (b.tier == t)])
            yt = y + OFFSET[t]
            ax.plot([lo, hi], [yt, yt], color=col, lw=1.1, solid_capstyle="round", zorder=2)
            ax.scatter([est], [yt], s=13 if marker == "o" else 10, marker=marker, zorder=3,
                       facecolors="white" if fill == "none" else col, edgecolors=col, linewidths=1.0)
    ax.set_title(title, fontsize=6.5, color=INK, pad=4)
    ax.axvline(0, color=MUTED, lw=0.6)
    ax.grid(axis="x", color=GRID, lw=0.5)
    ax.tick_params(axis="x", labelsize=6)
axes[0].set_xlim(-0.5, 22)
axes[0].set_ylim(len(ROWS) - 0.4, -0.6)
axes[0].set_yticks(range(len(ROWS)), [r[1] for r in ROWS])
for tick in axes[0].get_yticklabels()[:2]:
    tick.set_fontweight("bold")
fig.supxlabel("Residues continued with C-alpha within 2 A of the truth (mean; higher is better)", fontsize=7, y=0.1)
fig.subplots_adjust(left=0.13, right=0.99, top=0.6, bottom=0.3)
handles = [plt.Line2D([], [], marker=mk, ls="none", ms=4, mfc="white" if fl == "none" else MUTED, mec=MUTED,
                      label=f"{lab} ({n_prot[t]})") for t, lab, mk, fl in TIERS]
fig.legend(handles=handles, loc="center", ncol=3, fontsize=6, handletextpad=0.3, columnspacing=1.5, bbox_to_anchor=(0.56, 0.735))
fig.text(0.01, 0.985, "Claude Fable 5.2 and Opus 5.5 continue backbones furthest, in PDB and mmCIF files",
         ha="left", va="top", fontsize=8.5, fontweight="bold", color=INK)
fig.text(0.01, 0.9, "In the files they place 3-10 residues of obscure and new proteins within 2 A, and up to 17 of famous ones, rotated or not;\n"
         "in the tables 1-3, like Gemini 4 Carbon and GPT-6.2 Sol in every form.", ha="left", va="top", fontsize=6.8, color=INK)
fig.text(0.99, 0.05, "Continue a backbone for 30 residues from its first 20, effort low, no examples. As filed: the deposited file text; "
         "rotated: the same text with every coordinate rotated and moved.\n"
         "Points: mean over proteins; lines: 95% bootstrap CI over proteins. * GPT-6.2 Sol declined the plain prompt "
         "(it cannot reconstruct coordinates, it said); its row uses a best-guess prompt.",
         ha="right", va="top", fontsize=6.2, color=MUTED, linespacing=1.35, multialignment="right")
save(fig, "fig_b_continuation")
