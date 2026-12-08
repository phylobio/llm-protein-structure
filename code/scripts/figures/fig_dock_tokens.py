"""Docking tokens per placement -> figures/fig_dock_tokens.{png,pdf}. Free.

Left: median input tokens (what the model reads). Right: median output tokens, stacked as reasoning
(reported by the API for Fable via OpenRouter, GPT and Muse; for Opus the output minus the visible
reply) and the visible reply (tiktoken o200k). Scene format and PDB, each with its own output and
with the rigid move (R, t) as the output; all contact levels (176 placements per bar).

    uv run python scripts/figures/fig_dock_tokens.py
"""

import json

import matplotlib.pyplot as plt
import pandas as pd
import tiktoken
from matplotlib.patches import Patch

from structure_probe.figstyle import INK, MUTED, save

ENC = tiktoken.get_encoding("o200k_base")
MODELS = [("claude-fable-5-2", "Claude Fable 5.2"), ("gpt-6.2-sol", "GPT-6.2 Sol"), ("muse-spark-1.3", "Muse Spark 1.3"),
          ("claude-opus-5-5", "Claude Opus 5.5")]
CONDS = [("dock", "scene", "Scene"), ("dock_pose", "scene_pose", "Scene R,t"), ("dock", "pdb", "PDB"), ("dock_pose", "pdb_pose", "PDB R,t")]

rows = []
for m, _ in MODELS:
    for d, f, label in CONDS:
        for r in map(json.loads, open(f"results/{d}/{m}.jsonl")):
            if r.get("fmt") != f or r.get("level", 2) == 1 or "error" in r:
                continue
            u = r.get("usage") or {}
            out = u.get("output_tokens") or u.get("completion_tokens") or 0
            vis = len(ENC.encode(r["text"] or ""))
            rea = (u.get("completion_tokens_details") or u.get("output_tokens_details") or {}).get("reasoning_tokens")
            rows.append({"model": m, "cond": label, "inp": u.get("input_tokens") or u.get("prompt_tokens") or 0,
                         "think": rea if rea is not None else max(out - vis, 0), "vis": vis})
t = pd.DataFrame(rows).groupby(["model", "cond"])[["inp", "think", "vis"]].median()

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw={"width_ratios": [1, 1.25]})
w = 0.2
for i, (m, _) in enumerate(MODELS):
    for j, (_, _, label) in enumerate(CONDS):
        x = i + (j - 1.5) * w
        col = "#0072B2" if label.startswith("Scene") else "#000000"
        hatch = "////" if "R,t" in label else None
        inp, th, vi = t.loc[(m, label)]
        ax1.bar(x, inp / 1000, w * 0.92, color=col, hatch=hatch, edgecolor="white", lw=0)
        ax1.text(x, inp / 1000 + 1, label, rotation=90, ha="center", va="bottom", fontsize=5, color=MUTED)
        ax2.bar(x, th / 1000, w * 0.92, color="#56B4E9", hatch=hatch, edgecolor="white", lw=0)
        ax2.bar(x, vi / 1000, w * 0.92, bottom=th / 1000, color=col, hatch=hatch, edgecolor="white", lw=0)
        ax2.text(x, (th + vi) / 1000 + 0.25, label, rotation=90, ha="center", va="bottom", fontsize=5, color=MUTED)
for ax in (ax1, ax2):
    ax.set_xticks(range(len(MODELS)), [ml.replace("Claude ", "") for _, ml in MODELS], fontsize=6.2)
    ax.grid(axis="y", color="#ECEEF2", lw=0.5)
    ax.tick_params(axis="y", labelsize=6)
ax1.set_ylim(0, 75)
ax1.set_ylabel("median input tokens per placement (thousands)", fontsize=6.3)
ax1.set_title("Reading", fontsize=7, color=INK)
ax2.set_ylim(0, 19)
ax2.set_ylabel("median output tokens per placement (thousands)", fontsize=6.3)
ax2.set_title("Thinking and writing", fontsize=7, color=INK)
ax2.legend(handles=[Patch(color="#56B4E9", label="reasoning (hidden)"), Patch(color="#0072B2", label="visible reply, scene input"),
                    Patch(color="#000000", label="visible reply, PDB input"),
                    Patch(facecolor="white", edgecolor=MUTED, hatch="////", label="hatched: R and t as the output")],
           fontsize=5.5, frameon=False, loc="upper left")
fig.text(0.0, 1.02, "PDB is about 6 times longer to read; written out in full, it is also the longest reply",
         fontsize=8.5, fontweight="bold", color=INK, ha="left")
fig.text(0.0, -0.06, "44 dimers released after the cutoff, 0, 1, 2 and 4 contacts (176 placements per bar); effort low. Input: tokens as billed "
         "(each model's own tokenizer). Reasoning as reported by the API;\nOpus: output minus visible reply (estimate). Visible reply counted "
         "with tiktoken o200k. Bars stack medians, so their height is not the median total.", fontsize=5.5, color=MUTED, ha="left")
fig.tight_layout()
save(fig, "fig_dock_tokens")
print(t.round(0).to_string())
