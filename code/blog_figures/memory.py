"""Data for blog/figs/memory.html: with no contacts, Fable docks well-known complexes from memory. Free.

Blind docking (level 3, no contacts), chain B given in PDB, the model rewrites chain B in PDB
(fmt pdb): famous and obscure (2018-21) dimers from results/dock_old (data/dimers_old.tsv, 20 each),
new dimers from results/dock (44). Models without a run in every tier are left out. Acceptable: DockQ >= 0.23 (score_dock.py).

Expander: Fable on famous dimers at 0 and 1 contact, pooled over the four formats of
scripts/figures/fig_dock_old.py (pdb, scene, pdb_pose, scene_pose), and short verbatim excerpts of
Fable's pdb replies (results/dock_old/claude-fable-5-2.jsonl, read as text) for two complexes,
with their DockQ.

    uv run python blog/build/memory.py
"""

import json
import re
from pathlib import Path

import pandas as pd

FRAG = Path("blog/figs/memory.html")
MODELS = [("claude-fable-5-2", "Fable 5.2", "fable"), ("gpt-6.2-astra", "GPT-6.2 Astra", "astra"), ("gpt-6.2-sol", "GPT-6.2 Sol", "gpt"),
          ("muse-spark-1.3", "Muse Spark 1.3", "muse"), ("claude-opus-5-5", "Opus 5.5", "opus55")]
TIERS = [("famous", "Well-known"), ("obscure", "Obscure"), ("new", "New")]
POOL = ["pdb", "scene", "pdb_pose", "scene_pose"]
# (pdb, name, contacts, excerpt start, excerpt end): the excerpt is cut verbatim from the reply text
QUOTES = [("1YVB", "papain-like protease–cystatin", 0, "Chain A looks like a papain-family", "in the active-site cleft."),
          ("1YVB", "papain-like protease–cystatin", 1, "Only the stated contact", "is satisfied by construction"),
          ("2HBC", "haemoglobin α/β", 0, "This looks like a haemoglobin", "to form the α1β1 dimer."),
          ("2HBC", "haemoglobin α/β", 1, "This puts B 119 CA", "a crude guess")]
FMT = "pdb"


def main():
    old = pd.read_csv("results/dock_old/scored.tsv", sep="\t")
    new = pd.read_csv("results/dock/scored.tsv", sep="\t").assign(tier="new")
    pose = pd.read_csv("results/dock_pose/scored.tsv", sep="\t").assign(tier="new")
    d = pd.concat([old, new, pose])
    d = d[d.level > 1].drop_duplicates(["model", "pdb", "fmt", "hints_n"])
    rows = []
    for m, label, key in MODELS:
        n_ref = {t: len(d[(d.model == MODELS[0][0]) & (d.tier == t) & (d.fmt == FMT) & (d.hints_n == 0)]) for t, _ in TIERS}
        if any(len(d[(d.model == m) & (d.tier == t) & (d.fmt == FMT) & (d.hints_n == 0)]) < n_ref[t] for t, _ in TIERS):
            print("not yet fully scored, left out:", m)  # a run still in progress
            continue
        cells = []
        for t, _ in TIERS:
            g = d[(d.model == m) & (d.tier == t) & (d.fmt == FMT) & (d.hints_n == 0)]
            ok = int((g.dockq >= 0.23).sum())
            cells.append({"pct": round(100 * ok / len(g), 3), "ok": ok, "n": len(g)})
        rows.append({"label": label, "key": key, "cells": cells})
    fam = d[(d.model == "claude-fable-5-2") & (d.tier == "famous") & d.fmt.isin(POOL)]
    pooled = {str(h): {"ok": int((fam[fam.hints_n == h].dockq >= 0.23).sum()), "n": int((fam.hints_n == h).sum())} for h in (0, 1)}
    one = fam[fam.fmt == FMT]
    single = {str(h): {"ok": int((one[one.hints_n == h].dockq >= 0.23).sum()), "n": int((one.hints_n == h).sum())} for h in (0, 1)}
    recs = [r for r in map(json.loads, open("results/dock_old/claude-fable-5-2.jsonl")) if r["fmt"] == FMT and r["level"] > 1]
    quotes = []
    for pdb, name, h, a, b in QUOTES:
        r = next(r for r in recs if r["pdb"] == pdb and (r.get("hints_n") or 0) == h)
        i = r["text"].index(a)
        j = r["text"].index(b, i) + len(b)
        q = float(fam[(fam.pdb == pdb) & (fam.fmt == FMT) & (fam.hints_n == h)].dockq.iloc[0])
        quotes.append({"pdb": pdb, "name": name, "contacts": h, "text": r["text"][i:j], "dockq": round(q, 2)})
    data = {"tiers": [lab for _, lab in TIERS], "rows": rows, "pooled": pooled, "single": single, "quotes": quotes}
    html = FRAG.read_text()
    html = re.sub(r"/\*DATA\*/.*?/\*END\*/", lambda _: "/*DATA*/" + json.dumps(data, separators=(",", ":"), ensure_ascii=False) + "/*END*/", html, flags=re.S)
    FRAG.write_text(html)
    for r in rows:
        print(r["label"], [f'{c["ok"]}/{c["n"]}' for c in r["cells"]])
    print(pooled, single)
    for q in quotes:
        print(q["pdb"], q["contacts"], q["dockq"], q["text"])


if __name__ == "__main__":
    main()
