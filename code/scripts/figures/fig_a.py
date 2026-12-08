"""Figure A in the blog's style -> figures/fig_a_next_residue.{png,pdf} and figures/web/*.svg. Free.

One panel per representation, one row per model (grouped by lab, best to worst within a lab by
median psi error on PDB and mmCIF), three points per row: famous (hollow circle), obscure
(filled circle) and new proteins (filled diamond), each with a 95% interval from a bootstrap over
proteins. Values beyond a panel's scale are drawn as an arrow at its edge with the number.

    uv run python scripts/analysis/score.py results/a
    uv run python scripts/figures/fig_a.py
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from structure_probe.figstyle import GRID, INK, MUTED, color, save

GROUPS = [
    ("ANTHROPIC", [("claude-fable-5-2", "Claude Fable 5.2"), ("claude-opus-5-5", "Claude Opus 5.5"), ("claude-opus-5", "Claude Opus 5"),
                   ("claude-opus-4-7", "Claude Opus 4.7"), ("claude-opus-4-8", "Claude Opus 4.8")]),
    ("GOOGLE", [("gemini-4-carbon-or", "Gemini 4 Carbon"), ("gemini-4-neon-or", "Gemini 4 Neon")]),
    ("OPENAI", [("gpt-6.2-sol", "GPT-6.2 Sol")]),
    ("OPEN-WEIGHT, CHAT PROMPT", [("kimi-k3p1-pro", "Kimi K3.1 Pro")]),
    ("OPEN-WEIGHT, PLAIN CONTINUATION", [("raw:qwen3p8-2p4t-a95b", "Qwen 3.8"), ("raw:deepseek-v4p1-flash", "DeepSeek V4.1 Flash"),
                                         ("raw:minimax-m3", "MiniMax M3"), ("raw:kimi-k3p1-pro", "Kimi K3.1 Pro "),
                                         ("raw:glm-5p3", "GLM-5.3"), ("raw:nemotron-3-ultra-nvfp4", "Nemotron 3 Ultra")]),
]
FMT = [("pdb", "PDB, rotated", 40), ("pdb_orig", "PDB, as filed", 40), ("cif", "mmCIF", 40), ("table_o", "Coordinate table + O", 100), ("table", "Coordinate table", 150),
       ("angles", "Angle table", 30)]  # (format, title, x-axis limit in degrees)
TIERS = [("famous", "famous proteins", "o", "none"), ("old", "obscure proteins (2018-21)", "o", "fill"),
         ("recent", "new proteins (after the cutoff)", "D", "fill")]
OFFSET = {"famous": -0.22, "old": 0.0, "recent": 0.22}
RNG = np.random.default_rng(0)


def median_ci(g: pd.DataFrame, n: int = 1000) -> tuple[float, float, float]:
    groups = [v.psi.to_numpy() for _, v in g.groupby("pdb")]
    boot = [np.median(np.concatenate([groups[i] for i in RNG.integers(0, len(groups), len(groups))])) for _ in range(n)]
    return float(np.median(np.concatenate(groups))), *np.percentile(boot, [2.5, 97.5])


a = pd.concat([pd.read_csv(f"results/{d}/scored.tsv", sep="\t") for d in ("a", "a_raw")])
orig = pd.concat([pd.read_csv(f"results/{d}/scored.tsv", sep="\t") for d in ("a_orig", "a_orig_raw")])  # the same PDB cuts, deposited coordinates
a = pd.concat([a, orig.assign(fmt="pdb_orig")])
a["psi"] = a.psi_err.fillna(180.0)  # an unparsed reply counts as the worst error

rows, y = [], 0.0  # (y, model, label) and group headers
heads = []
for name, members in GROUPS:
    heads.append((y, name))
    y += 0.8
    for m, label in members:
        rows.append((y, m, label))
        y += 1.0
    y += 0.5

fig, axes = plt.subplots(1, len(FMT), figsize=(8.4, 0.24 * y + 0.75), sharey=True,
                         gridspec_kw={"wspace": 0.12})
for ax, (f, title, lim) in zip(axes, FMT):
    for yy, m, label in rows:
        col = color(label)
        if not ((a.model == m) & (a.fmt == f)).any():  # not run in this condition
            ax.text(lim * 0.5, yy, "not run", ha="center", va="center", fontsize=5.5, color=MUTED)
            continue
        ests = {t: median_ci(a[(a.model == m) & (a.fmt == f) & (a.tier == t)]) for t, *_ in TIERS}
        all_off = all(e[0] > lim for e in ests.values())
        if all_off:  # the whole row is off the scale: one arrow and the range of the three medians
            vals = [e[0] for e in ests.values()]
            ax.annotate("", xy=(lim, yy), xytext=(lim * 0.9, yy),
                        arrowprops={"arrowstyle": "-|>", "color": col, "lw": 1.0, "mutation_scale": 7}, zorder=3)
            ax.text(lim * 0.88, yy, f"{min(vals):.0f}-{max(vals):.0f}", ha="right", va="center", fontsize=5.5, color=MUTED)
            continue
        for t, _, marker, fill in TIERS:
            est, lo, hi = ests[t]
            yt = yy + OFFSET[t]
            ax.plot([min(lo, lim), min(hi, lim)], [yt, yt], color=col, lw=1.1, solid_capstyle="round", zorder=2)
            if est > lim:  # off the scale: an arrow at the edge and the value
                ax.annotate("", xy=(lim * 1.0, yt), xytext=(lim * 0.9, yt),
                            arrowprops={"arrowstyle": "-|>", "color": col, "lw": 1.0, "mutation_scale": 6}, zorder=3)
                ax.text(lim * 0.88, yt, f"{est:.0f}", ha="right", va="center", fontsize=5, color=MUTED)
                continue
            ax.scatter([est], [yt], s=13 if marker == "o" else 10, marker=marker, zorder=3,
                       facecolors="white" if fill == "none" else col, edgecolors=col, linewidths=1.0)
    ax.set_xlim(0, lim * 1.04)
    ax.set_title(title, fontsize=7, color=INK, pad=4)
    ax.axvline(0, color=MUTED, lw=0.6)
    ax.tick_params(axis="x", labelsize=6)
    ax.grid(axis="x", color=GRID, lw=0.5)
axes[0].set_ylim(y - 0.3, -0.6)
axes[0].set_yticks([r[0] for r in rows], [r[2] for r in rows])
for yy, name in heads:
    axes[0].text(-0.04, yy, name, transform=axes[0].get_yaxis_transform(), ha="right", va="center", fontsize=5.8,
                 fontweight="bold", color=MUTED)
for tick, (_, m, _) in zip(axes[0].get_yticklabels(), rows):
    if m in ("claude-fable-5-2", "claude-opus-5-5"):
        tick.set_fontweight("bold")
for ax in axes:  # highlight the two models that learned the PDB format
    for yy, m, _ in rows:
        if m in ("claude-fable-5-2", "claude-opus-5-5"):
            ax.axhspan(yy - 0.45, yy + 0.45, color="#FBEFEA", zorder=0, lw=0)
fig.supxlabel("Median error in the psi angle at the cut (degrees; lower is better)", fontsize=7, y=0.075)
fig.subplots_adjust(left=0.17, right=0.99, top=0.78, bottom=0.17)
handles = [plt.Line2D([], [], marker=mk, ls="none", ms=4, mfc="white" if fl == "none" else MUTED, mec=MUTED, label=lab)
           for _, lab, mk, fl in TIERS]
fig.legend(handles=handles, loc="center", ncol=3, fontsize=6, handletextpad=0.3, columnspacing=1.5, bbox_to_anchor=(0.58, 0.855))
fig.text(0.01, 0.985, "Claude Fable 5.2 and Opus 5.5 place the next residue best, and best in PDB and mmCIF files",
         ha="left", va="top", fontsize=8.5, fontweight="bold", color=INK)
fig.text(0.01, 0.94, "Every structure was randomly rotated and moved, so its coordinates are numbers that appear in no file. "
         "Given the deposited coordinates instead (PDB, as filed),\n"
         "the models under 30 degrees change by 4 degrees at most; only the least accurate (over 45 degrees) move more, either way.",
         ha="left", va="top", fontsize=6.8, color=INK)
fig.text(0.99, 0.045,
         "Predict the next residue of a protein backbone: 9 famous, 40 obscure and 22 new proteins, 3 cuts each, effort low, no examples.\n"
         "As filed: the same cuts in the deposited coordinates. Plain continuation: the bare text, no instruction or chat template.\n"
         "Points: median over cuts (an unparsed reply counts as 180 degrees); lines: 95% bootstrap\n"
         "CI over proteins; arrows: beyond the panel's scale, with the median. The coordinate tables hold the same numbers as the PDB file, without its format.",
         ha="right", va="top", fontsize=6.2, color=MUTED, linespacing=1.35, multialignment="right")
save(fig, "fig_a_next_residue")
