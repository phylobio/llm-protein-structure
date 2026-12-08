"""Data for blog/figs/docking.html: putting chain B back onto chain A from 4 contact pairs, with three answer forms:
chain B rewritten in PDB, only the rigid move (R, t) from the same PDB input, or chain B's one frame row in a
hierarchical scene with the same content (scene_bb). Free.

Reads the scored runs (scripts/analysis/score_dock.py; results/dock/scored.tsv for pdb and scene_bb,
results/dock_pose/scored.tsv for pdb_pose), keeping the latest record per case, and the contacts-only solver
(scripts/analysis/dock_hint_solver.py). Acceptable: DockQ >= 0.23; a reply with no readable placement is a miss.
Replies are only read as text, never run.

    uv run python blog/build/docking.py
"""

import json
import re
from pathlib import Path

import pandas as pd

FIG = Path("blog/figs/docking.html")
ACC = 0.23
MODELS = ["gpt-6.2-astra", "gpt-6.2-sol", "claude-fable-5-2", "muse-spark-1.3", "claude-opus-5-5"]
OUTS = {"pdb": ("dock", "pdb"), "pdb_rt": ("dock_pose", "pdb_pose"), "scene": ("dock", "scene_bb")}
# acceptable placements out of 44 at 4 contacts: pdb, pdb_rt, scene (None: not run)
EXPECTED = {"claude-fable-5-2": (39, 39, 36), "gpt-6.2-astra": (20, 41, 39), "gpt-6.2-sol": (13, 37, 36),
            "muse-spark-1.3": (24, 34, 16), "claude-opus-5-5": (20, 11, 17)}
KEY = ["model", "fmt", "pdb", "hints_n"]

runs = {r: pd.read_csv(f"results/{r}/scored.tsv", sep="\t") for r in ("dock", "dock_pose")}
runs = {r: g[g.hints_n.notna()].drop_duplicates(KEY, keep="last") for r, g in runs.items()}
solver = pd.read_csv("results/dock/hint_solver.tsv", sep="\t").groupby("hints_n").acceptable.mean()
n_complex = int(runs["dock"].pdb.nunique())

rates = {}
for m in MODELS:
    rates[m] = {}
    for key, (run, fmt) in OUTS.items():
        g = runs[run]
        g = g[(g.model == m) & (g.fmt == fmt)]
        if g.empty:
            continue
        rates[m][key] = {str(int(n)): {"k": int((q.dockq >= ACC).sum()), "acc": round(float((q.dockq >= ACC).mean()), 4),
                                       "placed": round(float(q.placed.astype(float).mean()), 4), "n": int(len(q))}
                         for n, q in g.groupby("hints_n")}
        assert all(v["n"] == n_complex for v in rates[m][key].values()), f"{m} {key}: incomplete"
    got = tuple(rates[m][k]["4"]["k"] if k in rates[m] else None for k in OUTS)
    assert got == EXPECTED[m], f"{m}: {got} != {EXPECTED[m]}"

data = {"models": MODELS, "rates": rates, "solver": {str(int(n)): round(float(v), 4) for n, v in solver.items()},
        "n_complex": n_complex}
html = FIG.read_text()
html = re.sub(r"const DATA = .*?;\n", lambda _: "const DATA = " + json.dumps(data, separators=(",", ":")) + ";\n", html, count=1)
FIG.write_text(html)

print(f"{n_complex} complexes; solver acceptable", {k: round(v * 100) for k, v in data["solver"].items()})
for m in MODELS:
    print(m, {k: f"{v['4']['k']}/{v['4']['n']} = {v['4']['acc'] * 100:.0f}% (read {v['4']['placed'] * 100:.0f}%)" for k, v in rates[m].items()})
