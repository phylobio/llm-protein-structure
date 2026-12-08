"""Data for blog/figs/effort_onecontact.html: on well-known complexes, one contact at low effort costs Fable its recalled
pose; a hint or more effort brings it back. Free.

The 20 famous dimers, answer = the rigid move R, t (fmt pdb_pose), DockQ >= 0.23 acceptable. Conditions: no
contacts at low effort; one contact at low, low + hint (a sentence asking to use what it knows about the complex),
medium, high. Numbers from blog/build/effort.py's dock() (scripts/analysis/effort_tables.py's final table, after
the reruns of cut replies), asserted there against the reference table.

    uv run python blog/build/effort_onecontact.py
"""

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from effort import CUT, MODELS, check, dock  # noqa: E402

FRAG = Path("blog/figs/effort_onecontact.html")
CONDS = [(0, "low"), (1, "low"), (1, "low+hint"), (1, "medium"), (1, "high")]


def main():
    after, tok = dock()
    check(after)
    fam = tok[tok.tier == "famous"]
    rows = []
    for m, label, key in MODELS:
        cells = []
        for h, c in CONDS:
            g = fam[(fam.base == m) & (fam.hints_n == h) & (fam.cond == c)]
            assert len(g) == 20, (m, h, c, len(g))
            ok = int(g.ok.sum())
            cells.append({"pct": round(100 * ok / len(g), 3), "ok": ok, "n": len(g), "tok": int(g.out_tokens.median()),
                          "cut": int(g.stop.isin(CUT).sum())})
        rows.append({"label": label, "key": key, "cells": cells})
    data = {"conds": [{"h": h, "c": c} for h, c in CONDS], "rows": rows}
    html = FRAG.read_text()
    html = re.sub(r"/\*DATA\*/.*?/\*END\*/", lambda _: "/*DATA*/" + json.dumps(data, separators=(",", ":")) + "/*END*/", html, flags=re.S)
    FRAG.write_text(html)
    for r in rows:
        print(r["label"], [f'{c["ok"]}/{c["n"]}={c["pct"]:.0f}% tok {c["tok"]}' for c in r["cells"]])


if __name__ == "__main__":
    main()
