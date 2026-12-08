"""Blog figure: next-residue psi error in PDB by model, dot + 95% bootstrap interval, grouped by lab
-> figures/blog_psi.{png,pdf}. Free.

    uv run python scripts/figures/blog_psi.py
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from structure_probe.figstyle import ACCENT, CLAUDE, GOOGLE, GPT, GREY, INK, MUTED, save

rng = np.random.default_rng(0)
a = pd.read_csv("results/a/scored.tsv", sep="\t")
a = a[a.fmt == "pdb"]


def boot(x: pd.DataFrame, col: str, b: int = 2000):
    g = [v[col].dropna().values for _, v in x.groupby("pdb")]
    m = [np.median(np.concatenate([g[i] for i in rng.integers(0, len(g), len(g))])) for _ in range(b)]
    return np.median(x[col].dropna()), *np.percentile(m, [2.5, 97.5])


GROUPS = [("ANTHROPIC", [("claude-fable-5-2", "Claude Fable 5.2"), ("claude-opus-5-5", "Claude Opus 5.5"), ("claude-opus-5", "Claude Opus 5"),
                         ("claude-opus-4-8", "Claude Opus 4.8"), ("claude-opus-4-7", "Claude Opus 4.7")]),
          ("OPENAI", [("gpt-6.2-sol", "GPT-6.2 Sol")]),
          ("GOOGLE", [("gemini-4-carbon-or", "Gemini 4 Carbon"), ("gemini-4-neon-or", "Gemini 4 Neon")]),
          ("META", [("muse-spark-1.3", "Muse Spark 1.3")]),
          ("OPEN-WEIGHT", [("kimi-k3p1-pro", "Kimi K3.1 Pro")])]
COL = {**CLAUDE, **GPT, "Gemini 4 Carbon": GOOGLE, "Gemini 4 Neon": "#8AB4F8", "Muse Spark 1.3": "#0866FF", "Kimi K3.1 Pro": GREY}
VMAX = 30
base, blo, bhi = boot(a[a.model == "claude-fable-5-2"], "knn_psi_err")

fig, ax = plt.subplots(figsize=(4.4, 4.0))
y, ticks, labels = 0, [], []
for g, models in GROUPS:
    ax.text(-0.5, y - 0.35, g, ha="right", va="center", fontsize=6, fontweight="bold", color=MUTED, transform=ax.get_yaxis_transform())
    y += 0.55
    for m, name in models:
        med, lo, hi = boot(a[a.model == m], "psi_err")
        top = hi < base
        if top:
            ax.axhspan(y - 0.42, y + 0.42, color=ACCENT, alpha=0.09, lw=0)
        c = COL[name]
        if med > VMAX:
            ax.annotate("", xy=(VMAX + 0.6, y), xytext=(VMAX - 1.6, y), arrowprops=dict(arrowstyle="-|>", color=c, lw=1.4))
            ax.text(VMAX + 1.0, y, f"{med:.0f}°", va="center", fontsize=6.5, color=MUTED)
        else:
            ax.plot([lo, min(hi, VMAX)], [y, y], color=c, lw=2.2, solid_capstyle="round")
            ax.plot(med, y, "o", color=c, ms=7 if top else 5.5, mec="white", mew=0.6, zorder=3)
            ax.text(max(min(hi, VMAX) + 0.6, (bhi + 0.4) if top else 0), y, f"{med:.1f}°", va="center", fontsize=8 if top else 6.5,
                    fontweight="bold" if top else "normal", color=INK if top else MUTED)
        ticks.append(y)
        labels.append(name)
        y += 1
    y += 0.25
ax.axvspan(blo, bhi, color=GREY, alpha=0.18, lw=0)
ax.axvline(base, color=MUTED, ls="--", lw=0.8)
ax.text(bhi + 0.4, -0.75, f"nearest-neighbour baseline, {base:.1f}°", fontsize=6, color=MUTED, va="center")
ax.set_yticks(ticks, labels)
for t, lab in zip(ax.get_yticklabels(), labels):
    if lab in ("Claude Fable 5.2", "Claude Opus 5.5"):
        t.set_fontweight("bold")
ax.set_ylim(y - 0.2, -1.2)
ax.set_xlim(0, VMAX + 4)
ax.set_xticks(range(0, VMAX + 1, 5), [f"{t}°" for t in range(0, VMAX + 1, 5)])
ax.set_xlabel("Next residue: psi error in a rotated PDB file (degrees, lower is better)")
ax.grid(axis="x", color="#ECEEF2", lw=0.5)
ax.set_axisbelow(True)
fig.text(0.5, 1.0, "Only Fable 5.2 and Opus 5.5 beat the baseline at reading PDB", ha="center", fontsize=8.5, fontweight="bold", color=INK)
fig.text(0.5, -0.04, "71 proteins (famous, obscure, released after the cutoff), 3 cuts each, structure turned at random;\n"
         "points: median, bars: 95% bootstrap interval over proteins. Effort low, no tools.", ha="center", fontsize=5.8, color=MUTED)
fig.tight_layout()
save(fig, "blog_psi")
