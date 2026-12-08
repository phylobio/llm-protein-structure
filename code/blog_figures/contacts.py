"""Data for blog/figs/contacts.html: contacts rotate docking into geometry. Free.

The 44 new dimers (released after the cutoff), chain B given in PDB, the model rewrites chain B in
PDB (results/dock, fmt pdb; score_dock.py). Share of placements acceptable
(DockQ >= 0.23) with 0 contacts (level 3) or 1, 2, 4 true contact pairs (level 2). Reference: the
contacts-only solver (results/dock/hint_solver.tsv, mean share of its solutions acceptable, as in
scripts/figures/fig_dock.py); it has no run at 0 contacts (nothing to solve), drawn as 0 there.
Table, for reference: only R, t asked (results/dock_pose, pdb_pose) and full-atom chains in, R, t out
(results/dock_full, pdb_full_pose).

    uv run python blog/build/contacts.py
"""

import json
import re
from pathlib import Path

import pandas as pd

FRAG = Path("blog/figs/contacts.html")
MODELS = [("claude-fable-5-2", "Fable 5.2", "fable"), ("gpt-6.2-astra", "GPT-6.2 Astra", "astra"), ("gpt-6.2-sol", "GPT-6.2 Sol", "gpt"),
          ("muse-spark-1.3", "Muse Spark 1.3", "muse"), ("claude-opus-5-5", "Opus 5.5", "opus55")]
HINTS = [0, 1, 2, 4]


def rows(d: pd.DataFrame, fmt: str) -> list:
    out = []
    for m, label, key in MODELS:
        if d[(d.model == m) & (d.fmt == fmt)].drop_duplicates(["pdb", "hints_n"]).shape[0] < 44 * len(HINTS):
            print(f"{fmt}: {m} not (fully) scored, left out")  # not run in this format, or still in progress
            continue
        cells = []
        for h in HINTS:
            g = d[(d.model == m) & (d.fmt == fmt) & (d.hints_n == h)].drop_duplicates("pdb")
            assert len(g) == 44, (m, fmt, h, len(g))
            ok = int((g.dockq >= 0.23).sum())
            cells.append({"pct": round(100 * ok / len(g), 3), "ok": ok, "n": len(g)})
        out.append({"label": label, "key": key, "cells": cells})
    return out


def main():
    d = pd.concat([pd.read_csv(f"results/{x}/scored.tsv", sep="\t") for x in ("dock", "dock_pose", "dock_full")])
    d = d[d.level > 1]
    sol = pd.read_csv("results/dock/hint_solver.tsv", sep="\t")
    s = sol.groupby("hints_n").acceptable.mean()
    data = {"hints": HINTS, "pdb": rows(d, "pdb"), "pdb_pose": rows(d, "pdb_pose"), "full": rows(d, "pdb_full_pose"),
            "solver": {"n": int(sol.pdb.nunique()), "pct": [None if h not in s.index else round(100 * float(s[h]), 3) for h in HINTS]}}
    html = FRAG.read_text()
    html = re.sub(r"/\*DATA\*/.*?/\*END\*/", lambda _: "/*DATA*/" + json.dumps(data, separators=(",", ":")) + "/*END*/", html, flags=re.S)
    FRAG.write_text(html)
    for k in ("pdb", "pdb_pose", "full"):
        for r in data[k]:
            print(k, r["label"], [f'{c["ok"]}/{c["n"]}' for c in r["cells"]])
    print("solver", data["solver"])


if __name__ == "__main__":
    main()
