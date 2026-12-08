"""Full-run tables and figures. Free.

A: per model, format and tier, the median error in psi at the cut (an unparsed reply counts as
180 deg), with a 95% interval from a bootstrap over proteins (cuts of one protein are not
independent). The nearest-neighbour baseline is drawn for reference.
B: per model, condition and tier, the mean run of residues continued with C-alpha within 2 A.

-> results/summary_a.tsv, results/summary_b.tsv, results/fig_a.png, results/fig_b.png

    uv run python scripts/analysis/score.py results/a
    uv run python scripts/analysis/score.py results/b
    uv run python scripts/analysis/full.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# best to worst by median psi error on PDB and mmCIF in experiment A (4.3, 6.1, 9.6, 12.6, 13.6, 13.8, 22.2, 79.6 deg);
# fixed in every figure
MODELS = ["claude-fable-5-2", "claude-opus-5-5", "claude-opus-5", "claude-opus-4-7", "claude-opus-4-8", "gemini-4-carbon-or",
          "gpt-6.2-sol", "kimi-k3p1-pro", "gpt-6.2-sol+guess"]
LABEL = {"gpt-6.2-sol+guess": "GPT-6.2 Sol, asked for a best guess (it declines the plain prompt)","claude-opus-4-7": "Opus 4.7", "claude-opus-4-8": "Opus 4.8", "claude-opus-5": "Opus 5", "claude-opus-5-5": "Opus 5.5",
         "claude-fable-5-2": "Fable 5.2", "gpt-6.2-sol": "GPT-6.2 Sol", "gemini-4-carbon-or": "Gemini 4 Carbon",
         "kimi-k3p1-pro": "Kimi K3.1 Pro"}
FMT = ["pdb", "cif", "table_o", "table", "angles"]
FMT_LABEL = {"pdb": "PDB", "cif": "mmCIF", "table_o": "coordinate table with O", "table": "coordinate table", "angles": "angle table"}
FMT_COL = {"pdb": "#b35806", "cif": "#f1a340", "table_o": "#998ec3", "table": "#542788", "angles": "#7f7f7f"}
TIERS = [("famous", "Famous proteins"), ("old", "Obscure proteins, released 2018-21"), ("recent", "New proteins, released after the models' cutoff")]
RNG = np.random.default_rng(0)


def boot(df: pd.DataFrame, col: str, n: int = 2000, stat=np.mean) -> tuple[float, float, float]:
    """stat of col and a 95% interval, resampling proteins."""
    groups = [g[col].to_numpy(float) for _, g in df.groupby("pdb")]
    est = stat(np.concatenate(groups))
    means = []
    for _ in range(n):
        pick = RNG.integers(0, len(groups), len(groups))
        means.append(stat(np.concatenate([groups[i] for i in pick])))
    lo, hi = np.percentile(means, [2.5, 97.5])
    return est, lo, hi


def summary_a() -> pd.DataFrame:
    a = pd.read_csv("results/a/scored.tsv", sep="\t")
    a["psi"] = a.psi_err.fillna(180.0)
    rows = []
    for (m, f, t), g in a.groupby(["model", "fmt", "tier"]):
        est, lo, hi = boot(g, "psi", stat=np.median)
        rows.append({"model": m, "fmt": f, "tier": t, "n": len(g), "proteins": g.pdb.nunique(), "parsed": g.parsed.mean(),
                     "psi_err": est, "lo": lo, "hi": hi, "ca_err": g.ca_err.median(), "knn_psi_err": g.knn_psi_err.median(),
                     "out_tokens": g.out_tokens.mean()})
    return pd.DataFrame(rows)


MODEL_COL = {"claude-fable-5-2": "#7f2704", "claude-opus-5-5": "#d94801", "claude-opus-5": "#fd8d3c", "claude-opus-4-7": "#fdae6b",
             "claude-opus-4-8": "#fdd0a2", "gemini-4-carbon-or": "#3182bd", "gpt-6.2-sol": "#4d4d4d", "kimi-k3p1-pro": "#756bb1"}  # Claude: darker = better
YMAX = {"pdb": 40, "cif": 40, "angles": 30}  # cut the axis here so the small errors stay readable
TIER_SHORT = {"famous": "famous", "old": "obscure\n(2018-21)", "recent": "new\n(after cutoff)"}


def fig_a() -> None:
    """One panel per format: median psi error by tier and model (an unparsed reply counts as 180 deg).
    Each panel has its own linear y-axis."""
    from matplotlib.patches import Patch

    a = pd.read_csv("results/a/scored.tsv", sep="\t")
    a["psi"] = a.psi_err.fillna(180.0)
    models = [m for m in MODELS if m in set(a.model)]
    tiers = [t for t, _ in TIERS]
    fig, axes = plt.subplots(1, len(FMT), figsize=(20, 5.2))
    w = 0.8 / len(models)
    for ax, f in zip(axes, FMT):
        for j, m in enumerate(models):
            x = np.arange(len(tiers)) + (j - (len(models) - 1) / 2) * w
            est, lo, hi = np.array([boot(a[(a.tier == t) & (a.fmt == f) & (a.model == m)], "psi", 1000, np.median) for t in tiers]).T
            top = YMAX.get(f)
            shown = np.minimum(est, top) if top else est
            ax.bar(x, shown, w, color=MODEL_COL[m])
            ax.errorbar(x, shown, yerr=[shown - np.minimum(lo, shown), np.minimum(hi, top or np.inf) - shown], fmt="none",
                        ecolor="k", lw=0.6)
            for xi, e in zip(x, est):
                if top and e > top:  # a bar cut at the top of the panel: its value is written above it
                    ax.text(xi, top, f"{e:.0f}", ha="center", va="bottom", fontsize=7, rotation=90)
        for i, t in enumerate(tiers):
            knn = a[a.tier == t].drop_duplicates(["pdb", "k"]).knn_psi_err.median()
            ax.hlines(knn, i - 0.45, i + 0.45, colors="k", linestyles="--", lw=1)
        ax.set_title(FMT_LABEL[f], fontsize=11)
        ax.set_xticks(range(len(tiers)), [TIER_SHORT[t] for t in tiers], fontsize=9)
        ax.set_ylim(0, YMAX[f] * 1.12 if f in YMAX else None)
        ax.grid(axis="y", color="0.9", lw=0.6)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("median psi error (degrees)")
    handles = [Patch(color=MODEL_COL[m], label=LABEL[m]) for m in models]
    handles.append(plt.Line2D([], [], color="k", ls="--", lw=1, label="baseline"))
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.905))
    fig.suptitle("Predicting the next residue of a protein backbone, by representation: error in the psi angle at the cut "
                 "(lower is better; each panel has its own scale;\nstructures rotated; black lines: 95% intervals over proteins; "
                 "famous 9, obscure 40, new 22 proteins, 3 cuts each; numbers: bars cut at the top)", fontsize=11, y=0.995)
    fig.tight_layout()
    fig.subplots_adjust(top=0.78)
    fig.savefig("results/fig_a.png", dpi=130)


CONDS = ["file_pdb:orig", "file_pdb:moved", "file_cif:orig", "file_cif:moved", "table:orig", "table:moved", "angles:orig"]
COND_LABEL = ["PDB file\nas filed", "PDB file\nrotated", "mmCIF file\nas filed", "mmCIF file\nrotated", "coord table\nas filed",
              "coord table\nrotated", "angle\ntable"]
TIER_COL = {"famous": "#b35806", "old": "#f1a340", "recent": "#998ec3"}


def summary_b() -> pd.DataFrame:
    b = pd.read_csv("results/b/scored.tsv", sep="\t")
    guess = Path("results/b_guess/scored.tsv")
    if guess.exists():
        g = pd.read_csv(guess, sep="\t")
        b = pd.concat([b, g.assign(model=g.model + "+guess")])
    rows = []
    for (m, c, t), g in b.groupby(["model", "cond", "tier"]):
        est, lo, hi = boot(g, "run_2A")
        rows.append({"model": m, "cond": c, "tier": t, "n": len(g), "run_2A": est, "lo": lo, "hi": hi,
                     "written": g.written.mean(), "text_run": g.text_run.mean() if "text_run" in g else np.nan,
                     "out_tokens": g.out_tokens.mean()})
    return pd.DataFrame(rows)


def fig_b(s: pd.DataFrame) -> None:
    models = [m for m in MODELS if m in set(s.model)]
    fig, axes = plt.subplots(len(models), 1, figsize=(12, 2.8 * len(models)), sharex=True, sharey=True)
    w = 0.26
    for ax, m in zip(np.atleast_1d(axes), models):
        for j, (t, title) in enumerate(TIERS):
            d = s[(s.model == m) & (s.tier == t)].set_index("cond").reindex(CONDS)
            x = np.arange(len(CONDS)) + (j - 1) * w
            ax.bar(x, d.run_2A, w, color=TIER_COL[t], label=f"{title.split(',')[0]} ({d.n.max():.0f})")
            ax.errorbar(x, d.run_2A, yerr=[d.run_2A - d.lo, d.hi - d.run_2A], fmt="none", ecolor="k", lw=0.7)
        ax.set_title(LABEL[m], loc="left", fontsize=10)
        ax.set_ylabel("residues within 2 A")
        ax.spines[["top", "right"]].set_visible(False)
    np.atleast_1d(axes)[0].legend(frameon=False, fontsize=8)
    np.atleast_1d(axes)[-1].set_xticks(range(len(CONDS)), COND_LABEL, fontsize=8)
    fig.suptitle("Continuing a backbone for 30 residues from the first 20: residues placed within 2 A of the truth\n"
                 "(higher means the structure is recalled; bars: 95% intervals over proteins)", fontsize=11)
    fig.tight_layout()
    fig.savefig("results/fig_b.png", dpi=130)


if __name__ == "__main__":
    pd.set_option("display.width", 220)
    sa = summary_a()
    sa.to_csv("results/summary_a.tsv", sep="\t", index=False)
    fig_a()
    print(sa.pivot_table(index=["tier", "model"], columns="fmt", values="psi_err").round(1).to_string())
    sb = summary_b()
    sb.to_csv("results/summary_b.tsv", sep="\t", index=False)
    fig_b(sb)
    print(sb.pivot_table(index=["tier", "model"], columns="cond", values="run_2A").round(1).to_string())
