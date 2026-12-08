"""Data for blog/figs/app_sidechains.html: adding side chains changes almost nothing. Free.

The 44 new dimers, the model answers with the rigid move R, t. Backbone only in: results/dock_pose (fmt pdb_pose);
full-atom chains (with side chains) in: results/dock_full (fmt pdb_full_pose). Share of placements acceptable
(DockQ >= 0.23, score_dock.py; scored.tsv keeps the latest record per case) with 0, 1, 2, 4 true contacts.
GPT-6.2 Astra has no side-chain run and is left out.

    uv run python blog/build/app_sidechains.py
"""

import json
import re
from pathlib import Path

import pandas as pd

FRAG = Path("blog/figs/app_sidechains.html")
MODELS = [("claude-fable-5-2", "Fable 5.2", "fable"), ("gpt-6.2-astra", "GPT-6.2 Astra", "astra"), ("gpt-6.2-sol", "GPT-6.2 Sol", "gpt"),
          ("muse-spark-1.3", "Muse Spark 1.3", "muse"), ("claude-opus-5-5", "Opus 5.5", "opus55")]
HINTS = [0, 1, 2, 4]
# reference numbers (acceptable, k of 44 at 0/1/2/4 contacts) given with the task
REF = {"full": {"claude-fable-5-2": [1, 7, 27, 40], "gpt-6.2-sol": [0, 2, 25, 37], "muse-spark-1.3": [0, 4, 18, 32], "claude-opus-5-5": [0, 2, 3, 12]},
       "bb": {"claude-fable-5-2": [0, 3, 29, 39], "gpt-6.2-sol": [1, 6, 23, 37], "muse-spark-1.3": [0, 2, 18, 34], "claude-opus-5-5": [0, 3, 6, 11]}}


def counts(d: pd.DataFrame, m: str, fmt: str) -> list | None:
    g = d[(d.model == m) & (d.fmt == fmt)]
    if g.empty:
        return None
    out = []
    for h in HINTS:
        q = g[g.hints_n == h]
        assert len(q) == 44 and q.pdb.is_unique, (m, fmt, h, len(q))
        out.append(int((q.dockq >= 0.23).sum()))
    return out


def main():
    bb = pd.read_csv("results/dock_pose/scored.tsv", sep="\t")
    full = pd.read_csv("results/dock_full/scored.tsv", sep="\t")
    rows, missing = [], []
    for m, label, key in MODELS:
        f = counts(full, m, "pdb_full_pose")
        if f is None:
            missing.append(label)
            continue
        b = counts(bb, m, "pdb_pose")
        assert f == REF["full"][m] and b == REF["bb"][m], (m, f, b)
        rows.append({"label": label, "key": key, "full": f, "bb": b})
    data = {"hints": HINTS, "n": 44, "rows": rows, "missing": missing}
    html = FRAG.read_text()
    html = re.sub(r"/\*DATA\*/.*?/\*END\*/", lambda _: "/*DATA*/" + json.dumps(data, separators=(",", ":")) + "/*END*/", html, flags=re.S)
    FRAG.write_text(html)
    for r in rows:
        print(r["label"], "side chains", r["full"], "backbone", r["bb"])
    print("left out (no side-chain run):", missing)


if __name__ == "__main__":
    main()
