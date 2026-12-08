"""scene vs scene_bb vs PDB docking (results/dock and results/dock_pose scored.tsv): share acceptable (DockQ >= 0.23)
by contacts given, median input/output tokens per placement, unparsed and truncated placements, and the
scene_bb run's cost (OpenRouter's reported cost for Fable and Muse; tokens x list price for Opus and GPT). Free.

    uv run python scripts/analysis/dock_scene_bb.py
"""

import json

import numpy as np
import pandas as pd

PRICE = {"claude-opus-5-5": (4, 20), "gpt-6.2-sol": (2, 10), "gpt-6.2-astra": (2, 10)}  # $ per million in/out
CUT = ("length", "max_tokens", "incomplete")

s = pd.concat([pd.read_csv("results/dock/scored.tsv", sep="\t"), pd.read_csv("results/dock_pose/scored.tsv", sep="\t")])
s = s[(s.level > 1) & s.fmt.isin(["pdb", "pdb_pose", "scene", "scene_bb"])]
models = sorted(s[s.fmt == "scene_bb"].model.unique())
print("% acceptable (DockQ >= 0.23) by contacts given, n = 44 each")
for m in models:
    t = s[s.model == m].pivot_table(index="fmt", columns="hints_n", values="dockq", aggfunc=lambda v: 100 * (v >= 0.23).mean())
    n = s[s.model == m].pivot_table(index="fmt", columns="hints_n", values="dockq", aggfunc="size")
    print(f"\n{m}\n" + t.reindex(["pdb", "pdb_pose", "scene", "scene_bb"]).round(0).to_string()
          + ("" if (n == 44).all().all() else f"\n  (incomplete: n =\n{n.to_string()})"))

def latest(m):  # a case asked again (a truncated reply rerun at the model's limit) counts once: its latest record
    out = {}
    for r in map(json.loads, open(f"results/dock/{m}.jsonl")):
        if "error" not in r:
            out[r["id"]] = r
    return out.values()


rows = []
for m in models:
    for r in latest(m):
        if r["fmt"] not in ("pdb", "scene", "scene_bb") or r["level"] == 1:
            continue
        u = r.get("usage") or {}
        i, o = u.get("input_tokens") or u.get("prompt_tokens") or 0, u.get("output_tokens") or u.get("completion_tokens") or 0
        rows.append({"model": m, "fmt": r["fmt"], "in": i, "out": o, "cut": r.get("stop") in CUT})
t = pd.DataFrame(rows)
place = s.groupby(["model", "fmt"]).agg(unparsed=("placed", lambda v: int((~v.astype(bool)).sum())))
tab = t.groupby(["model", "fmt"]).agg(n=("in", "size"), med_in=("in", "median"), med_out=("out", "median"), truncated=("cut", "sum"))
print("\nPer placement: median input/output tokens; unparsed (no placement read) and truncated (latest record cut at its limit)")
print(tab.join(place).to_string())

cost = []
for m in models:
    for r in map(json.loads, open(f"results/dock/{m}.jsonl")):
        if r["fmt"] == "scene_bb" and "error" not in r:
            u = r.get("usage") or {}
            i, o = u.get("input_tokens") or u.get("prompt_tokens") or 0, u.get("output_tokens") or u.get("completion_tokens") or 0
            cost.append({"model": m, "cost": i * PRICE[m][0] / 1e6 + o * PRICE[m][1] / 1e6 if m in PRICE else u.get("cost", np.nan)})
c = pd.DataFrame(cost).groupby("model").cost.agg(["size", "sum"]).round(2)
print(f"\nscene_bb cost (every call, reruns included; interface question included):\n{c.to_string()}\ntotal ${c['sum'].sum():.2f}")
