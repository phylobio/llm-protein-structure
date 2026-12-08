"""Data for blog/figs/app_formats.html: every answer form that avoids rewriting PDB works for the GPT models. Free.

The 44 new dimers, 4 true contacts; share of placements acceptable (DockQ >= 0.23, score_dock.py; scored.tsv keeps
the latest record per case; no placement read = 0) per model and answer form: chain B rewritten in PDB (results/dock,
pdb), the rigid move R, t (results/dock_pose, pdb_pose), the scene's chain row with C-alpha only (scene) or the full
backbone (scene_bb, same content as PDB), USD (usd_tree) and Blender (blender). A form a model has no run in is null.
Reference: the contacts-only solver (results/dock/hint_solver.tsv, mean share acceptable, as blog/build/contacts.py).

    uv run python blog/build/app_formats.py
"""

import json
import re
from pathlib import Path

import pandas as pd

FRAG = Path("blog/figs/app_formats.html")
MODELS = [("claude-fable-5-2", "Fable 5.2", "fable"), ("gpt-6.2-astra", "GPT-6.2 Astra", "astra"), ("gpt-6.2-sol", "GPT-6.2 Sol", "gpt"),
          ("muse-spark-1.3", "Muse Spark 1.3", "muse"), ("claude-opus-5-5", "Opus 5.5", "opus55")]
FORMS = [("pdb", "dock", "pdb"), ("rt", "dock_pose", "pdb_pose"), ("scene", "dock", "scene"), ("scene_bb", "dock", "scene_bb"),
         ("usd", "dock", "usd_tree"), ("blender", "dock", "blender")]


def main():
    runs = {r: pd.read_csv(f"results/{r}/scored.tsv", sep="\t") for r in ("dock", "dock_pose")}
    rows = []
    for m, label, key in MODELS:
        cells = []
        for _, run, fmt in FORMS:
            g = runs[run]
            g = g[(g.model == m) & (g.fmt == fmt) & (g.hints_n == 4)]
            if g.empty:
                cells.append(None)
                continue
            assert len(g) == 44 and g.pdb.is_unique, (m, fmt, len(g))
            ok = int((g.dockq >= 0.23).sum())
            cells.append({"ok": ok, "n": 44})
        rows.append({"label": label, "key": key, "cells": cells})
    sol = pd.read_csv("results/dock/hint_solver.tsv", sep="\t")
    data = {"forms": [f for f, _, _ in FORMS], "rows": rows, "solver": round(100 * float(sol[sol.hints_n == 4].acceptable.mean()), 3)}
    html = FRAG.read_text()
    html = re.sub(r"/\*DATA\*/.*?/\*END\*/", lambda _: "/*DATA*/" + json.dumps(data, separators=(",", ":")) + "/*END*/", html, flags=re.S)
    FRAG.write_text(html)
    print("forms", data["forms"])
    for r in rows:
        print(f'{r["label"]:15}', ["—" if c is None else f'{c["ok"]}/44 {100 * c["ok"] / 44:.0f}%' for c in r["cells"]])
    print("solver", data["solver"])


if __name__ == "__main__":
    main()
