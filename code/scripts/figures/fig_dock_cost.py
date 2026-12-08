"""Docking cost per placement -> figures/fig_dock_cost.{png,pdf}. Free.

Mean US dollars per placement (all contact levels), split into reading the input and writing the
output, for the scene format and PDB, each with its own output and with the rigid move (R, t) as
the output. Fable and Muse: the cost OpenRouter reports; Opus and GPT: tokens x list price
(Opus 4/20, GPT 2/10 dollars per million input/output tokens; GPT's price not checked).

    uv run python scripts/figures/fig_dock_cost.py
"""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from structure_probe.figstyle import INK, MUTED, save

PRICE = {"claude-opus-5-5": (4, 20), "gpt-6.2-sol": (2, 10)}
MODELS = [("claude-fable-5-2", "Claude Fable 5.2"), ("gpt-6.2-sol", "GPT-6.2 Sol"), ("muse-spark-1.3", "Muse Spark 1.3"),
          ("claude-opus-5-5", "Claude Opus 5.5")]
CONDS = [("dock", "scene", "Scene, own output"), ("dock_pose", "scene_pose", "Scene in, R and t out"),
         ("dock", "pdb", "PDB, own output"), ("dock_pose", "pdb_pose", "PDB in, R and t out")]


def split(r: dict) -> tuple[float, float]:
    u = r.get("usage") or {}
    if r["model"] in PRICE:
        pi, po = PRICE[r["model"]]
        i = u.get("input_tokens") or u.get("prompt_tokens") or 0
        o = u.get("output_tokens") or u.get("completion_tokens") or 0
        return i * pi / 1e6, o * po / 1e6
    c = u.get("cost_details") or {}
    return c.get("upstream_inference_prompt_cost", np.nan), c.get("upstream_inference_completions_cost", np.nan)


rows = []
for m, _ in MODELS:
    for d, f, label in CONDS:
        for r in map(json.loads, open(f"results/{d}/{m}.jsonl")):
            if r.get("fmt") == f and r.get("level", 2) > 1 and "error" not in r:
                rows.append({"model": m, "cond": label, **dict(zip(("inp", "out"), split(r)))})
c = pd.DataFrame(rows).groupby(["model", "cond"])[["inp", "out"]].mean()

fig, ax = plt.subplots(figsize=(6.4, 3.0))
w = 0.2
for i, (m, _) in enumerate(MODELS):
    for j, (_, _, label) in enumerate(CONDS):
        x = i + (j - 1.5) * w
        a, b = c.loc[(m, label)]
        hatch = "////" if "R and t" in label else None
        ax.bar(x, a, w * 0.92, color="#B9C4D0", hatch=hatch, edgecolor="white", lw=0, label="reading the input" if i == j == 0 else None)
        ax.bar(x, b, w * 0.92, bottom=a, color="#0072B2" if label.startswith("Scene") else "#000000", hatch=hatch, edgecolor="white", lw=0)
        ax.text(x, a + b + 0.012, label.replace(", own output", "").replace(" in, R and t out", " R,t"), rotation=90,
                ha="center", va="bottom", fontsize=5.2, color=MUTED)
from matplotlib.patches import Patch  # noqa: E402

handles = [Patch(color="#B9C4D0", label="reading the input"), Patch(color="#0072B2", label="writing the output (scene input)"),
           Patch(color="#000000", label="writing the output (PDB input)"),
           Patch(facecolor="white", edgecolor=MUTED, hatch="////", label="hatched: R and t as the output")]
ax.set_xticks(range(len(MODELS)), [ml for _, ml in MODELS], fontsize=6.5)
ax.set_ylim(0, 1.3)
ax.set_yticks(np.arange(0, 1.21, 0.2), [f"${v:.2f}" for v in np.arange(0, 1.21, 0.2)], fontsize=6)
ax.set_ylabel("mean cost per placement (US dollars)", fontsize=6.5)
ax.grid(axis="y", color="#ECEEF2", lw=0.5)
ax.legend(handles=handles, fontsize=5.6, frameon=False, loc="upper right")
fig.text(0.0, 1.02, "PDB costs more even when it only writes R and t: reading it is the bill",
         fontsize=8.5, fontweight="bold", color=INK, ha="left")
fig.text(0.0, -0.06, "44 dimers released after the cutoff, 0, 1, 2 and 4 contacts (176 placements per bar); effort low. "
         "Fable and Muse: cost reported by OpenRouter;\nOpus and GPT: tokens x list price (Opus \\$4/\\$20, GPT \\$2/\\$10 per million "
         "input/output tokens; GPT's not checked).", fontsize=5.6, color=MUTED, ha="left")
fig.tight_layout()
save(fig, "fig_dock_cost")
print((c.assign(total=c.inp + c.out)).round(3).to_string())
