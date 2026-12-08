"""Layer 2 figure -> figures/fig_l2_read_structure.{png,pdf}. Free.

Two conformations of one sequence; for each "which of B and C is closer to A?" question whose
answer flips between them, the share answered right in both. Left: working allowed (10
questions per conformation). Right: asked to answer at a glance, without calculating (26
questions). Points: share over flip questions; bars: 95% bootstrap CI over protein pairs.

    uv run python scripts/analysis/score_l2.py results/l2 && uv run python scripts/analysis/score_l2.py results/l2_b
    uv run python scripts/figures/fig_l2.py
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from structure_probe.figstyle import INK, MUTED, color, save

MODELS = [("claude-fable-5-2", "Claude Fable 5.2"), ("claude-opus-5-5", "Claude Opus 5.5"),
          ("gemini-4-carbon-or", "Gemini 4 Carbon"), ("gpt-6.2-sol", "GPT-6.2 Sol")]
FMT = [("pdb", "PDB"), ("layered", "Layered"), ("layered_contacts", "Layered +\nsegment contacts"), ("angles", "Angle table"),
       ("seq", "Sequence\nonly")]
RNG = np.random.default_rng(0)


def flip_pairs(d: str) -> pd.DataFrame:
    s = pd.read_csv(f"results/{d}/scored.tsv", sep="\t")
    return s[s.kind == "flip"].groupby(["model", "fmt", "pair", "q"]).correct.all().reset_index()


def share_ci(g: pd.DataFrame, n: int = 2000) -> tuple[float, float, float]:
    by = [v.correct.to_numpy(float) for _, v in g.groupby("pair")]
    boot = [np.concatenate([by[i] for i in RNG.integers(0, len(by), len(by))]).mean() for _ in range(n)]
    return float(np.concatenate(by).mean()), *np.percentile(boot, [2.5, 97.5])


fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True, gridspec_kw={"wspace": 0.08})
panels = [("l2", "Working allowed"), ("l2_b", "Asked not to calculate")]
for ax, (d, title) in zip(axes, panels):
    f = flip_pairs(d)
    for k, (m, label) in enumerate(MODELS):
        x = np.arange(len(FMT)) + (k - 1.5) * 0.12
        est = np.array([share_ci(f[(f.model == m) & (f.fmt == fm)]) for fm, _ in FMT])
        ax.plot(x, est[:, 0], color=color(label), lw=0.8, marker="o", ms=3.5, label=label, zorder=3)
        ax.vlines(x, est[:, 1], est[:, 2], color=color(label), lw=0.8, zorder=2)
    ax.axhline(0.25, color=MUTED, ls="--", lw=0.7)
    ax.text(len(FMT) - 0.5, 0.27, "chance", ha="right", fontsize=5.5, color=MUTED)
    ax.set_xticks(range(len(FMT)), [lab for _, lab in FMT], fontsize=6)
    ax.set_title(title, fontsize=7.5, color=INK)
    ax.set_ylim(0, 1.02)
    ax.grid(axis="y", color="#ECEEF2", lw=0.5)
    ax.grid(axis="x", visible=False)
axes[0].set_ylabel("flip questions right in both conformations", fontsize=6.5)
axes[0].legend(fontsize=6, loc="center right", bbox_to_anchor=(1.0, 0.62))
fig.subplots_adjust(left=0.09, right=0.99, top=0.8, bottom=0.27)
fig.text(0.01, 0.98, "Given coordinates, models tell which residues moved closer; given angles or the sequence alone, they cannot",
         ha="left", va="top", fontsize=8, fontweight="bold", color=INK)
fig.text(0.01, 0.905, "Two conformations of one protein (60 pairs, 3-32 A apart): is B or C closer to A, where the answer flips between them.",
         ha="left", va="top", fontsize=6.5, color=INK)
fig.text(0.99, 0.06, "Each conformation rotated on its own; effort low. Asked not to calculate, Claude Opus 5.5 wrote only the answers, while GPT-6.2 Sol\n"
         "still reasoned for about 560 tokens per prompt and Gemini's reasoning is not reported, so the right panel compares formats within\n"
         "a model, not models. Points: share over flip questions; bars: 95% bootstrap CI over protein pairs.",
         ha="right", va="top", fontsize=5.8, color=MUTED, linespacing=1.35, multialignment="right")
save(fig, "fig_l2_read_structure")
