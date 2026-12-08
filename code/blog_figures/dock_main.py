"""Data for blog/figs/dock_main.html: without contacts only remembered complexes are placed; given contacts the
models reason, and with more thinking reach what a contact-and-symmetry solver reaches. Free.

Docking with the rigid move R, t as the answer (fmt pdb_pose), share acceptable (DockQ >= 0.23), on three tiers:
famous (20) and obscure (20) from the old set, new (44, released after every model's cutoff). 0, 1 or 4 true
contacts; low effort at 0/1/4, low + hint, medium and high at 1/4 (low + hint also at 0). Model numbers from
blog/build/effort.py's dock() (scripts/analysis/effort_tables.py's final table: a reply cut at our limit was rerun
once at the model's maximum, the last attempt counts, still cut is a failure), asserted there against the
reference table.

Solvers, per tier and number of contacts, from results/dock/sym_solver.tsv (scripts/analysis/dock_sym_solver.py),
a complex with no kept solution counting as a miss (its report()):
- contacts only: co_random, the share of the contact-only solver's solutions that are acceptable (on the new set
  the same as results/dock/hint_solver.tsv, asserted);
- contacts + symmetry: all_maxc, homodimers placed as an exact 2-fold, the kept solution with the most buried
  interface; heterodimers fall back to the contacts-only solver.

    uv run python blog/build/dock_main.py
"""

import json
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from effort import MODELS, check, dock  # noqa: E402

FRAG = Path("blog/figs/dock_main.html")
TIERS = [("famous", "well-known", 20), ("obscure", "obscure", 20), ("new", "new", 44)]
HINTS = [0, 1, 4]
CONDS = ["low", "low+hint", "medium", "high"]


def main():
    after, tok = dock()
    check(after)
    sol = pd.read_csv("results/dock/sym_solver.tsv", sep="\t")
    hs = pd.read_csv("results/dock/hint_solver.tsv", sep="\t").groupby("hints_n").acceptable.mean()
    f = lambda x: float(x.fillna(0).mean())  # noqa: E731
    tiers = []
    for t, label, n in TIERS:
        s = sol[sol.tier == t]
        assert s.pdb.nunique() == n
        co = [None] + [round(100 * f(s[s.hints_n == h].co_random), 3) for h in (1, 4)]
        sym = [None] + [round(100 * f(s[s.hints_n == h].all_maxc), 3) for h in (1, 4)]
        if t == "new":
            assert all(abs(co[i] - 100 * hs[h]) < 1e-3 for i, h in ((1, 1), (2, 4)))
        one = s[s.hints_n == 1]
        models = []
        for m, mlabel, key in MODELS:
            cells = {}
            for c in CONDS:
                row = []
                for h in HINTS:
                    g = tok[(tok.base == m) & (tok.tier == t) & (tok.hints_n == h) & (tok.cond == c)]
                    if not len(g):
                        row.append(None)
                        continue
                    assert len(g) == n, (m, t, h, c, len(g))
                    ok = int(g.ok.sum())
                    row.append({"pct": round(100 * ok / n, 3), "ok": ok})
                cells[c] = row
            models.append({"label": mlabel, "key": key, "cells": cells})
        tiers.append({"key": t, "label": label, "n": n, "homo": int((one.kind == "homo").sum()), "c2": int(one.c2.sum()),
                      "co": co, "sym": sym, "models": models})
    data = {"hints": HINTS, "tiers": tiers}
    html = FRAG.read_text()
    html = re.sub(r"/\*DATA\*/.*?/\*END\*/", lambda _: "/*DATA*/" + json.dumps(data, separators=(",", ":")) + "/*END*/", html, flags=re.S)
    FRAG.write_text(html)
    for tr in tiers:
        print(tr["label"], f'n={tr["n"]} homo={tr["homo"]} c2={tr["c2"]}', "solver co", tr["co"], "sym", tr["sym"])
        for mo in tr["models"]:
            print("  ", mo["label"], {c: [None if x is None else f'{x["ok"]}/{tr["n"]}={x["pct"]:.0f}' for x in r] for c, r in mo["cells"].items()})


if __name__ == "__main__":
    main()
