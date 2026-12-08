"""Blog figures, the rest of the post, in the style of blog_psi.py -> figures/blog_*.{png,pdf}. Free.

blog_rotation: psi error as filed vs after a random rotation, per model.
blog_chain: whole-chain lDDT on new proteins, with and without an earlier relative, with references.
blog_memory: Claude Fable 5.2 on famous, obscure and new structures (next residue; complexes with no hints).
blog_pdb_scene: docking with four contacts, PDB against a scene, per model.
blog_tokens: docking accuracy (scene, PDB with R and t, PDB rewritten) and tokens per placement.

    uv run python scripts/figures/blog_more.py
"""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from structure_probe.figstyle import ACCENT, CLAUDE, GOOGLE, GPT, GREY, INK, MUTED, save

COL = {**CLAUDE, **GPT, "Gemini 4 Carbon": GOOGLE, "Gemini 4 Neon": "#8AB4F8", "Muse Spark 1.3": "#0866FF", "Kimi K3.1 Pro": GREY}
NAME = {"claude-fable-5-2": "Claude Fable 5.2", "claude-opus-5-5": "Claude Opus 5.5", "claude-opus-5": "Claude Opus 5",
        "claude-opus-4-8": "Claude Opus 4.8", "claude-opus-4-7": "Claude Opus 4.7", "gpt-6.2-sol": "GPT-6.2 Sol",
        "gemini-4-carbon-or": "Gemini 4 Carbon", "gemini-4-neon-or": "Gemini 4 Neon", "muse-spark-1.3": "Muse Spark 1.3", "kimi-k3p1-pro": "Kimi K3.1 Pro"}
rng = np.random.default_rng(0)


def title(fig, t, note):
    fig.text(0.5, 1.0, t, ha="center", fontsize=8.5, fontweight="bold", color=INK)
    fig.text(0.5, -0.05, note, ha="center", fontsize=5.8, color=MUTED)


def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * p, 100 * (c - h), 100 * (c + h)


def rows_axis(ax, names, bold=()):
    ax.set_yticks(range(len(names)), names)
    for t in ax.get_yticklabels():
        if t.get_text() in bold:
            t.set_fontweight("bold")
    ax.set_ylim(len(names) - 0.4, -0.8)
    ax.grid(axis="x", color="#ECEEF2", lw=0.5)
    ax.set_axisbelow(True)


# rotation
r = pd.read_csv("results/a/scored.tsv", sep="\t"); o = pd.read_csv("results/a_orig/scored.tsv", sep="\t")
order = ["claude-fable-5-2", "claude-opus-5-5", "claude-opus-5", "claude-opus-4-8", "claude-opus-4-7", "gpt-6.2-sol", "gemini-4-carbon-or",
         "gemini-4-neon-or", "muse-spark-1.3", "kimi-k3p1-pro"]
fig, ax = plt.subplots(figsize=(4.4, 3.4))
VMAX = 30
for i, m in enumerate(order):
    a = r[(r.model == m) & (r.fmt == "pdb")].psi_err.median(); b = o[(o.model == m) & (o.fmt == "pdb")].psi_err.median()
    c, top = COL[NAME[m]], a < 8
    if top:
        ax.axhspan(i - 0.42, i + 0.42, color=ACCENT, alpha=0.09, lw=0)
    if a > VMAX and b > VMAX:
        ax.text(VMAX, i, f"{b:.0f}° → {a:.0f}°, off scale", va="center", ha="right", fontsize=6, color=MUTED)
        continue
    ax.plot([b, a], [i, i], color=c, lw=1.6, alpha=0.6)
    ax.plot(b, i, "o", mfc="white", mec=c, mew=1.4, ms=6)
    ax.plot(a, i, "o", color=c, ms=7 if top else 5.5, mec="white", mew=0.6, zorder=3)
    ax.text(max(a, b) + 0.8, i, f"{b:.1f} → {a:.1f}", va="center", fontsize=7.5 if top else 6.3, fontweight="bold" if top else "normal",
            color=INK if top else MUTED)
rows_axis(ax, [NAME[m] for m in order], ("Claude Fable 5.2", "Claude Opus 5.5"))
ax.set_xlim(0, VMAX + 1); ax.set_xticks(range(0, 31, 5), [f"{t}°" for t in range(0, 31, 5)])
ax.set_xlabel("Next residue: psi error in PDB (degrees, lower is better)")
ax.plot([], [], "o", mfc="white", mec=MUTED, mew=1.4, label="coordinates as filed"); ax.plot([], [], "o", color=MUTED, label="turned and moved at random")
ax.legend(loc="upper right", frameon=False)
title(fig, "Rotating the structure changes nothing: Fable is at 3.8° either way",
      "The same 71 proteins, 3 cuts each, as deposited and after a random rotation (median 142°) and translation. Effort low.")
fig.tight_layout(); save(fig, "blog_rotation")

# whole chain
s = pd.read_csv("results/c_new/scored.tsv", sep="\t"); t = pd.read_csv("results/c_new/template.tsv", sep="\t"); e = pd.read_csv("results/c_new/esmfold.tsv", sep="\t")
has = set(t[t.template.notna()].pdb); s = s[s.seq == True]


def bmed(v):
    v = np.asarray(v); m = [np.median(rng.choice(v, len(v))) for _ in range(2000)]
    return np.median(v), *np.percentile(m, [2.5, 97.5])


items = [(NAME[m], s[s.model == m]) for m in ["claude-fable-5-2", "claude-opus-5-5", "gpt-6.2-sol", "gemini-4-carbon-or", "muse-spark-1.3"]]
fig, ax = plt.subplots(figsize=(4.4, 3.2))
names = []
for i, (n, g) in enumerate(items + [("ESMFold, sequence only", e), ("Copy the relative", t)]):
    names.append(n)
    c = COL.get(n, GREY)
    for dy, sub, filled in ((-0.15, g[g.pdb.isin(has)], True), (0.15, g[~g.pdb.isin(has)], False)):
        if n == "Copy the relative" and not filled:
            continue
        md, lo, hi = bmed(sub.lddt)
        ax.plot([lo, hi], [i + dy, i + dy], color=c, lw=1.6, alpha=0.7)
        ax.plot(md, i + dy, "o", color=c if filled else "white", mec=c, mew=1.4, ms=6.5 if filled else 6)
        ax.text(hi + 0.015, i + dy, f"{md:.2f}", va="center", fontsize=6.3, color=INK if i == 0 else MUTED, fontweight="bold" if i == 0 else "normal")
ax.axhspan(-0.45, 0.45, color=ACCENT, alpha=0.09, lw=0)
ax.axvline(0.25, color=MUTED, ls="--", lw=0.8); ax.text(0.26, -0.6, "ideal helix, 0.25", fontsize=6, color=MUTED, va="center")
ax.axhline(len(items) - 0.5, color="#ECEEF2", lw=0.8)
rows_axis(ax, names, ("Claude Fable 5.2",))
ax.set_xlim(0, 1.05); ax.set_xlabel("Whole chain from 20 residues and the sequence: lDDT (higher is better)")
ax.plot([], [], "o", color=MUTED, label="an earlier relative exists (13)"); ax.plot([], [], "o", mfc="white", mec=MUTED, mew=1.4, label="no earlier relative (28)")
ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.47), frameon=False)
title(fig, "Whole chains: where a relative exists, copying it does as well as Fable",
      "41 proteins released after the cutoff; points: median, bars: 95% bootstrap interval. ESMFold is given the sequence only.")
fig.tight_layout(); save(fig, "blog_chain")

# memory (Fable)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(4.6, 2.3))
tiers = ["famous", "obscure", "new"]
shade = [CLAUDE["Claude Fable 5.2"], CLAUDE["Claude Opus 5"], CLAUDE["Claude Opus 4.7"]]
ps = [2.7, 3.7, 5.1]; filed = [1.9, 4.1, 4.2]; dk = [33.8, 3.8, 1.1]
a1.bar(tiers, ps, color=shade, width=0.55); a1.plot(tiers, filed, "o", mfc="white", mec=INK, mew=1.2, ms=5, label="as filed")
for i, v in enumerate(ps):
    a1.text(i, max(v, filed[i]) + 0.25, f"{v:.1f}°", ha="center", fontsize=7, fontweight="bold" if i == 0 else "normal")
a1.set_title("Next residue: psi error", fontsize=7.5); a1.set_ylim(0, 6.5); a1.set_yticks([]); a1.legend(frameon=False, loc="upper left", fontsize=6)
a2.bar(tiers, dk, color=shade, width=0.55)
for i, v in enumerate(dk):
    a2.text(i, v + 1, f"{v:.0f}%", ha="center", fontsize=7, fontweight="bold" if i == 0 else "normal")
a2.set_title("Complex with no hints: docked", fontsize=7.5); a2.set_ylim(0, 40); a2.set_yticks([])
for a in (a1, a2):
    a.spines["left"].set_visible(False); a.tick_params(axis="x", length=0)
title(fig, "Fable remembers famous complexes; its local geometry holds up on new proteins",
      "Claude Fable 5.2. Famous: classic and heavily studied structures; obscure: released 2018–2021; new: after the cutoff.")
fig.tight_layout(); save(fig, "blog_memory")

# PDB -> scene
d = pd.read_csv("results/dock/scored.tsv", sep="\t"); d = d[(d.level > 1) & (d.hints_n == 4)]
ms = [("gpt-6.2-sol", "no"), ("claude-fable-5-2", "yes"), ("muse-spark-1.3", "no"), ("claude-opus-5-5", "yes")]
fig, ax = plt.subplots(figsize=(4.4, 2.2))
for i, (m, k) in enumerate(ms):
    c = COL[NAME[m]]
    p = 100 * (d[(d.model == m) & (d.fmt == "pdb")].dockq >= 0.23).mean(); q = 100 * (d[(d.model == m) & (d.fmt == "scene")].dockq >= 0.23).mean()
    ax.annotate("", xy=(q - 1.5, i), xytext=(p + 1.5, i), arrowprops=dict(arrowstyle="-|>", color=c, lw=1.6))
    ax.plot(p, i, "o", mfc="white", mec=c, mew=1.4, ms=6); ax.plot(q, i, "o", color=c, ms=7.5, mec="white", mew=0.6)
    ax.text(p - 2.5, i, f"{p:.0f}%", ha="right", va="center", fontsize=6.3, color=MUTED)
    ax.text(q + 2.5, i, f"{q:.0f}%", va="center", fontsize=7.5, fontweight="bold")
    ax.text(1, i - 0.32, "knows PDB" if k == "yes" else "never learned PDB", va="center", fontsize=5.6, color=MUTED, style="italic")
rows_axis(ax, [NAME[m] for m, _ in ms]); ax.set_xlim(0, 100)
ax.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
ax.set_xlabel("Complexes put back acceptably with four contacts (DockQ ≥ 0.23)")
ax.plot([], [], "o", mfc="white", mec=MUTED, mew=1.4, label="written as PDB"); ax.plot([], [], "o", color=MUTED, label="written as a scene")
ax.legend(loc="lower right", frameon=False)
title(fig, "Written as a 3D scene, every model docks better",
      "44 new dimers, each model's own output. GPT left 35% of PDB replies unfinished; no placement reached high quality (DockQ ≥ 0.80).")
fig.tight_layout(); save(fig, "blog_pdb_scene")

# tokens
p2 = pd.read_csv("results/dock_pose/scored.tsv", sep="\t"); p2 = p2[p2.hints_n == 4]


def toks(m, d_, f):
    tot, inp = [], []
    for rr in map(json.loads, open(f"results/{d_}/{m}.jsonl")):
        if rr.get("fmt") != f or rr.get("level", 2) == 1 or "error" in rr:
            continue
        u = rr.get("usage") or {}; i_ = u.get("input_tokens") or u.get("prompt_tokens") or 0; o_ = u.get("output_tokens") or u.get("completion_tokens") or 0
        tot.append(i_ + o_); inp.append(i_)
    return np.median(inp) / 1000, (np.median(tot) - np.median(inp)) / 1000


conds = [("scene", "dock", "scene", "scene, one pose row"), ("pdb_rt", "dock_pose", "pdb_pose", "PDB, only R and t"), ("pdb", "dock", "pdb", "PDB, every C-alpha rewritten")]
mods = ["claude-fable-5-2", "gpt-6.2-sol", "muse-spark-1.3", "claude-opus-5-5"]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(5.2, 2.8), sharey=True, gridspec_kw={"width_ratios": [1, 1]})
names = []
for i, m in enumerate(mods):
    c = COL[NAME[m]]
    for j, (_, dd, f, lab) in enumerate(conds):
        y = i * 3.6 + j
        src = d if dd == "dock" else p2
        q = src[(src.model == m) & (src.fmt == f)].dockq
        acc, lo, hi = wilson((q >= 0.23).sum(), len(q))
        mk = "o" if j != 1 else "s"
        a1.plot([lo, hi], [y, y], color=c, lw=1.4, alpha=0.6)
        a1.plot(acc, y, mk, color=c if j < 2 else "white", mec=c, mew=1.3, ms=6 if j == 0 else 5)
        if j == 0:
            a1.text(hi + 3, y, f"{acc:.0f}%", va="center", fontsize=6.5, fontweight="bold")
        inp, out = toks(m, dd, f)
        a2.barh(y, inp, color=c, alpha=0.3, height=0.7); a2.barh(y, out, left=inp, color=c, height=0.7)
        a2.text(inp + out + 1.5, y, f"{inp + out:.0f}k", va="center", fontsize=6.3, fontweight="bold" if j == 0 else "normal", color=INK if j == 0 else MUTED)
    names.append((i * 3.6 + 1, NAME[m]))
a1.set_yticks([y for y, _ in names], [n for _, n in names]); a1.set_ylim(3 * 3.6 + 2.6, -0.8)
a1.set_xlim(0, 105); a1.set_xticks([0, 50, 100], ["0%", "50%", "100%"]); a1.set_title("Docked acceptably (4 contacts)", fontsize=7.5)
a2.set_xlim(0, 75); a2.set_xticks([0, 20, 40, 60], ["0", "20k", "40k", "60k"]); a2.set_title("Tokens per placement (light: read)", fontsize=7.5)
for a in (a1, a2):
    a.grid(axis="x", color="#ECEEF2", lw=0.5); a.set_axisbelow(True)
a1.plot([], [], "o", color=MUTED, label=conds[0][3]); a1.plot([], [], "s", color=MUTED, ms=5, label=conds[1][3])
a1.plot([], [], "o", color="white", mec=MUTED, mew=1.3, ms=5, label=conds[2][3])
fig.legend(loc="upper center", bbox_to_anchor=(0.55, 0.93), ncol=3, frameon=False, fontsize=6)
title(fig, "A scene docks as well as PDB at its best, with about 5× fewer tokens",
      "44 new dimers; within each model: scene, PDB asked only for R and t, PDB rewritten. Tokens: medians over 0–4 contacts, as billed.")
fig.tight_layout(rect=(0, 0, 1, 0.9)); save(fig, "blog_tokens")
