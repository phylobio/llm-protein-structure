"""Figure C in the blog's style -> figures/fig_c_whole_chain.{png,pdf}, figures/web/*.svg. Free.

Write the rest of a backbone from its first 20 residues, a chunk at a time. Rows: models, the two
baselines and ESMFold; panels: given the full sequence or not; points: obscure (circle) and new
proteins (diamond), median C-alpha lDDT of the written part with a 95% bootstrap CI over proteins.

    uv run python scripts/analysis/score_c.py results/c && uv run python scripts/analysis/esmfold_ref.py
    uv run python scripts/figures/fig_c.py
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from structure_probe.figstyle import GREY, GRID, INK, MUTED, PROTEIN_LM, color, save

ROWS = [("claude-fable-5-2", "Claude Fable 5.2"), ("claude-opus-5-5", "Claude Opus 5.5"),
        ("claude-opus-5-5-high", "Claude Opus 5.5, effort high"), ("gemini-4-carbon-or", "Gemini 4 Carbon"),
        ("gpt-6.2-sol", "GPT-6.2 Sol"), ("similar segments", "Baseline: similar segments"),
        ("ideal helix", "Baseline: ideal helix"), ("ESMFold", "ESMFold (sequence only)")]
TIERS = [("old", "obscure proteins (2018-21)", "o"), ("recent", "new proteins (after the cutoff)", "D")]
OFFSET = {"old": -0.15, "recent": 0.15}
RNG = np.random.default_rng(0)


def median_ci(v: np.ndarray, n: int = 2000) -> tuple[float, float, float]:
    boot = [np.median(v[RNG.integers(0, len(v), len(v))]) for _ in range(n)]
    return float(np.median(v)), *np.percentile(boot, [2.5, 97.5])


# obscure proteins from the first run; new proteins from the second (41), except effort high (first run's 10)
first = pd.read_csv("results/c/scored.tsv", sep="\t")
tier = first.dropna(subset=["tier"]).drop_duplicates("pdb").set_index("pdb").tier
first["tier"] = first.pdb.map(tier)
new = pd.read_csv("results/c_new/scored.tsv", sep="\t").assign(tier="recent")
e_first = pd.read_csv("results/c/esmfold.tsv", sep="\t")
e_new = pd.read_csv("results/c_new/esmfold.tsv", sep="\t").assign(tier="recent")
in_new = set(new.model)
d = pd.concat([first[(first.tier == "old") | ~first.model.isin(in_new)], new,
               e_first[e_first.tier == "old"], e_new])
n_prot = d[d.model == "claude-fable-5-2"].drop_duplicates("pdb").groupby("tier").size()

fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3), sharey=True, gridspec_kw={"wspace": 0.08})
for ax, (with_seq, title) in zip(axes, ((True, "Given the full sequence"), (False, "Not given the sequence"))):
    for y, (m, label) in enumerate(ROWS):
        if m == "ESMFold" and not with_seq:
            ax.text(0.5, y, "needs the sequence", ha="center", va="center", fontsize=5.5, color=MUTED)
            continue
        base = m in ("similar segments", "ideal helix")
        col = PROTEIN_LM if m == "ESMFold" else GREY if base else color(label.split(",")[0])
        if m in ("claude-fable-5-2",):
            ax.axhspan(y - 0.42, y + 0.42, color="#FBEFEA", zorder=0, lw=0)
        sel = d[(d.model == m) & ((d.seq == with_seq) | base | (m == "ESMFold"))]
        for t, _, marker in TIERS:
            v = sel[sel.tier == t].lddt.to_numpy()
            if not len(v):
                continue
            est, lo, hi = median_ci(v)
            yt = y + OFFSET[t]
            ax.plot([lo, hi], [yt, yt], color=col, lw=1.1, solid_capstyle="round", zorder=2)
            ax.scatter([est], [yt], s=13 if marker == "o" else 10, marker=marker, color=col, zorder=3)
    ax.set_title(title, fontsize=7, color=INK, pad=4)
    ax.set_xlim(0, 1)
    ax.grid(axis="x", color=GRID, lw=0.5)
    ax.tick_params(axis="x", labelsize=6)
axes[0].set_ylim(len(ROWS) - 0.5, -0.6)
axes[0].set_yticks(range(len(ROWS)), [r[1] for r in ROWS])
axes[0].get_yticklabels()[0].set_fontweight("bold")
fig.supxlabel("C-alpha lDDT of the residues written (median; 1 = the true structure)", fontsize=7, y=0.1)
fig.subplots_adjust(left=0.27, right=0.98, top=0.68, bottom=0.27)
handles = [plt.Line2D([], [], marker=mk, ls="none", ms=4, color=MUTED, label=f"{lab} ({n_prot[t]})") for t, lab, mk in TIERS]
fig.legend(handles=handles, loc="center", ncol=2, fontsize=6, handletextpad=0.3, columnspacing=1.5, bbox_to_anchor=(0.62, 0.79))
fig.text(0.01, 0.985, "Given the sequence, only Claude Fable 5.2 writes whole new backbones clearly better than a baseline, far below ESMFold",
         ha="left", va="top", fontsize=8.5, fontweight="bold", color=INK)
fig.text(0.01, 0.92, "New proteins: Fable 5.2 0.44, Opus 5.5 0.34, baselines 0.25, ESMFold 0.91. Given the deposited coordinates instead of rotated ones,\n"
         "Fable 5.2 and Opus 5.5 do no better on obscure proteins (0.58 vs 0.61, 0.38 vs 0.40), so the file's numbers are not recalled.",
         ha="left", va="top", fontsize=6.8, color=INK)
fig.text(0.98, 0.045, "Write the rest of a rotated backbone (PDB format) from its first 20 residues, up to 25 residues per call, each call "
         "continuing the model's own text; effort low unless stated.\nUnwritten residues score 0. Baselines: from the same 20 residues, "
         "an ideal alpha helix, or the most similar stretches in 300 other structures, rolled forward.\n"
         "ESMFold folds the sequence alone. Effort high: 10 new proteins (first run). Points: median over proteins; lines: 95% bootstrap CI.",
         ha="right", va="top", fontsize=6.2, color=MUTED, linespacing=1.35, multialignment="right")
save(fig, "fig_c_whole_chain")
