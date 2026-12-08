"""Data for blog/figs/generalize.html: on the 44 dimers released after training, no model places chain B without
clues; with four true contact pairs most models place most of them, close to a solver using the same pairs. Free.

Answer as the rigid move R, t (results/dock_pose/scored.tsv, fmt pdb_pose), low effort, latest record per case;
acceptable = DockQ >= 0.23 (as blog/build/docking.py). Solver: mean share acceptable in results/dock/hint_solver.tsv
(as blog/build/contacts.py). Note: Opus 5.5 at medium effort, 4 contacts, new tier, from blog/build/effort.py's dock().

    uv run python blog/build/generalize.py
"""

import importlib.util
import json
import re
from pathlib import Path

import pandas as pd

FIG = Path("blog/figs/generalize.html")
ACC = 0.23
MODELS = [("claude-fable-5-2", "Fable 5.2", "fable"), ("gpt-6.2-astra", "GPT-6.2 Astra", "astra"), ("gpt-6.2-sol", "GPT-6.2 Sol", "gpt"),
          ("muse-spark-1.3", "Muse Spark 1.3", "muse"), ("claude-opus-5-5", "Opus 5.5", "opus55")]
EXPECTED = {"claude-fable-5-2": (0, 39), "gpt-6.2-astra": (1, 41), "gpt-6.2-sol": (1, 37), "muse-spark-1.3": (0, 34), "claude-opus-5-5": (0, 11)}
KEY = ["model", "fmt", "pdb", "hints_n"]

d = pd.read_csv("results/dock_pose/scored.tsv", sep="\t")
d = d[d.hints_n.notna() & (d.fmt == "pdb_pose")].drop_duplicates(KEY, keep="last")
n = int(d.pdb.nunique())
assert n == 44, n
rows = []
for m, label, key in MODELS:
    cells = []
    for h in (0, 4):
        g = d[(d.model == m) & (d.hints_n == h)]
        assert len(g) == n, (m, h, len(g))
        k = int((g.dockq >= ACC).sum())
        cells.append({"k": k, "pct": round(100 * k / n, 3)})
    assert (cells[0]["k"], cells[1]["k"]) == EXPECTED[m], (m, cells)
    rows.append({"label": label, "key": key, "cells": cells})

solver = round(100 * float(pd.read_csv("results/dock/hint_solver.tsv", sep="\t").groupby("hints_n").acceptable.mean()[4]), 3)
assert round(solver) == 90, solver

spec = importlib.util.spec_from_file_location("effort_build", "blog/build/effort.py")
eff = importlib.util.module_from_spec(spec)
spec.loader.exec_module(eff)
after, _ = eff.dock()
g = after[(after.base == "claude-opus-5-5") & (after.tier == "new") & (after.hints_n == 4) & (after.cond == "medium")]
assert len(g) == 44, len(g)
opus_med = round(100 * float(g.ok.mean()), 3)
assert round(opus_med) == 82, opus_med

data = {"n": n, "rows": rows, "solver": solver, "opus_medium": opus_med}
html = FIG.read_text()
html = re.sub(r"/\*DATA\*/.*?/\*END\*/", lambda _: "/*DATA*/" + json.dumps(data, separators=(",", ":")) + "/*END*/", html, flags=re.S)
FIG.write_text(html)
for r in rows:
    print(r["label"], [f'{c["k"]}/{n} = {c["pct"]:.0f}%' for c in r["cells"]])
print(f"solver {solver:.1f}%, Opus 5.5 medium {opus_med:.1f}%")
