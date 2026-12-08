"""Score docking replies -> results/<dir>/scored.tsv and a printed summary. Free.

Level 1: F1 of the interface residues named, per chain, averaged (an interface residue = a C-alpha
within 8 A of one in the other chain); reference: naming every residue.
Levels 2 and 3: C-alpha DockQ of where B was put (structure_probe.dock.dockq); no placement read = 0;
reference: B left where it was given.

    uv run python scripts/analysis/score_dock.py results/dock_pilot
    uv run python scripts/analysis/score_dock.py results/dock --skip=gpt-6.2-astra   # leave out a run in progress

A case asked again (a truncated reply rerun at a higher limit) counts once: its latest record.
"""

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from structure_probe import dock

sys.path.insert(0, "scripts/probe")
from run_dock import complexes  # noqa: E402


def f1(named: set, true: set) -> float:
    if not named or not true:
        return 0.0
    tp = len(named & true)
    return 2 * tp / (len(named) + len(true))


if __name__ == "__main__":
    d = Path(sys.argv[1])
    if d.name.startswith("dock_effort"):  # both sets: the old famous and obscure dimers and the new ones
        import run_dock
        geo = {}
        for old in (True, False):
            run_dock.OLD = old
            geo.update({s.pdb: (a, b, b_true) for s, _, a, _, b, b_true, _ in complexes(pilot=False)})
    else:
        geo = {s.pdb: (a, b, b_true) for s, _, a, _, b, b_true, _ in complexes(pilot="pilot" in d.name)}
    rows = []
    skip = set(next((a.split("=")[1] for a in sys.argv if a.startswith("--skip=")), "").split(","))
    for p in sorted(d.glob("*.jsonl")):
        if p.stem in skip:
            continue
        latest = {}
        for r in map(json.loads, p.open()):
            if "error" not in r:
                latest[r["id"]] = r
        for r in latest.values():
            if r["pdb"] not in geo:
                continue
            a, b, b_true = geo[r["pdb"]]
            native = dock.contacts(a[:, 1], b_true[:, 1])
            row = {"model": r["model"], "pdb": r["pdb"], "kind": r["kind"], "fmt": r["fmt"], "level": r["level"],
                   "hints_n": r.get("hints_n", 4 if r["level"] == 2 else 0 if r["level"] == 3 else None),
                   "relatives": r["relatives"], "tier": r.get("tier", "new"), "out_tokens": (r.get("usage") or {}).get("output_tokens") or (r.get("usage") or {}).get("completion_tokens")}
            if r["level"] == 1:
                true_a, true_b = {i + 1 for i, _ in native}, {j + 1 for _, j in native}
                got = {}
                for m in re.finditer(r"\{[^{}]*\}", r["text"], re.S):
                    try:
                        got = json.loads(m.group(0))
                    except json.JSONDecodeError:
                        continue
                got = got if isinstance(got, dict) else {}
                ga = {int(x) for x in (got.get("A") or []) if str(x).lstrip("-").isdigit()}
                gb = {int(x) for x in (got.get("B") or []) if str(x).lstrip("-").isdigit()}
                row["f1"] = (f1(ga, true_a) + f1(gb, true_b)) / 2
                row["f1_all"] = (f1(set(range(1, len(a) + 1)), true_a) + f1(set(range(1, len(b) + 1)), true_b)) / 2
            else:
                pred = dock.placed_b(r["text"], r["fmt"], b)
                row["placed"] = pred is not None
                row.update(dock.dockq(a[:, 1], pred, b_true[:, 1]) if pred is not None else {"dockq": 0.0, "fnat": 0.0})
                row["dockq_left"] = dock.dockq(a[:, 1], b[:, 1], b_true[:, 1])["dockq"]
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(d / "scored.tsv", sep="\t", index=False)
    pd.set_option("display.width", 220)
    if (df.level == 1).any():  # the rigid-move runs (dock_pose) ask no interface question
        l1 = df[df.level == 1].groupby(["model", "fmt"])[["f1", "f1_all"]].mean().round(2)
        print("Level 1, interface F1 (reference: naming every residue):\n" + l1.to_string())
    if "full" in sys.argv or not d.name.endswith("pilot"):
        place = df[df.level > 1]
        print("\nPutting B back: share acceptable (DockQ >= 0.23) by contacts given")
        print(place.pivot_table(index=["model", "fmt"], columns="hints_n", values="dockq", aggfunc=lambda v: (v >= 0.23).mean()).round(2).to_string())
        print("\nMean DockQ by contacts given")
        print(place.pivot_table(index=["model", "fmt"], columns="hints_n", values="dockq", aggfunc="mean").round(2).to_string())
        print("\nShare placed (a placement could be read)")
        print(place.pivot_table(index=["model", "fmt"], columns="hints_n", values="placed", aggfunc="mean").round(2).to_string())
        sys.exit(0)
    for lv in (2, 3):
        t = df[df.level == lv].groupby(["model", "fmt"]).agg(placed=("placed", "mean"), dockq=("dockq", "mean"),
                                                              fnat=("fnat", "mean"), irms=("irms", "median"),
                                                              acceptable=("dockq", lambda v: (v >= 0.23).mean()),
                                                              tokens=("out_tokens", "mean")).round(2)
        print(f"\nLevel {lv}, DockQ (acceptable >= 0.23):\n" + t.to_string())
