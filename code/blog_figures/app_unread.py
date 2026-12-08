"""Data for blog/figs/app_unread.html: GPT models often don't write chain B as PDB; other failures are rare. Free.

The 44 new dimers, 0/1/2/4 contacts (176 placements per model and answer form). A placement is unread when
structure_probe.dock.placed_b reads nothing from the reply (scored.tsv `placed` False; for PDB: fewer chain-B
C-alpha ATOM records than half of chain B). Each unread PDB reply is put in one class, checked in this order,
from its text alone (replies are only read, never run):
  cut     - stopped at the output limit (stop reason length / max_tokens / max_output_tokens)
  formula - wrote the move as a formula or a script to apply (x' = ..., a python/awk program) instead of the records
  few     - wrote some chain-B C-alpha records, fewer than half of the chain (as counted in blog/build/docking.py)
  none    - wrote no chain-B C-alpha record at all
Contrast: unread share for R, t (results/dock_pose, pdb_pose), scene and scene_bb (results/dock).

    uv run python blog/build/app_unread.py
"""

import json
import re
from pathlib import Path

import pandas as pd

FRAG = Path("blog/figs/app_unread.html")
MODELS = [("claude-fable-5-2", "Fable 5.2", "fable"), ("gpt-6.2-astra", "GPT-6.2 Astra", "astra"), ("gpt-6.2-sol", "GPT-6.2 Sol", "gpt"),
          ("muse-spark-1.3", "Muse Spark 1.3", "muse"), ("claude-opus-5-5", "Opus 5.5", "opus55")]
CUT = {"length", "max_tokens", "max_output_tokens"}
CLASSES = ["cut", "formula", "few", "none"]
B_CA = re.compile(r"^ATOM\s+\d+\s+CA\s+\w+\s+B\s", re.M)
FORMULA = re.compile(r"print\(|printf|sys\.stdout|\bdef \w+\(|\bawk\b|\\mapsto|\(x',|x'\s*&?=|x_B'")


def cause(r: dict) -> str:
    t = r["text"]
    if r.get("stop") in CUT:
        return "cut"
    if FORMULA.search(t):
        return "formula"
    return "few" if B_CA.search(t) else "none"


def hints_n(r: dict) -> float:
    return float(r["hints_n"] if r.get("hints_n") is not None else 4 if r["level"] == 2 else 0)


def main():
    dock = pd.read_csv("results/dock/scored.tsv", sep="\t")
    dock = dock[dock.level > 1]
    pose = pd.read_csv("results/dock_pose/scored.tsv", sep="\t")
    rows = []
    for m, label, key in MODELS:
        s = dock[(dock.model == m) & (dock.fmt == "pdb")]
        assert len(s) == 176 and s.pdb.nunique() == 44, (m, len(s))
        miss = set(zip(s[~s.placed.astype(bool)].pdb, s[~s.placed.astype(bool)].hints_n))
        latest = {}
        for r in map(json.loads, open(f"results/dock/{m}.jsonl")):
            if "error" not in r:  # the latest record per case, as score_dock.py
                latest[r["id"]] = r
        got = {c: 0 for c in CLASSES}
        for r in latest.values():
            if r["fmt"] == "pdb" and r["level"] > 1 and (r["pdb"], hints_n(r)) in miss:
                got[cause(r)] += 1
        assert sum(got.values()) == len(miss), (m, got, len(miss))

        def unread(d, fmt):
            g = d[(d.model == m) & (d.fmt == fmt)]
            return None if g.empty else {"k": int((~g.placed.astype(bool)).sum()), "n": int(len(g))}
        rows.append({"label": label, "key": key, "n": int(len(s)), "pdb": got,
                     "other": {"rt": unread(pose, "pdb_pose"), "scene": unread(dock, "scene"), "scene_bb": unread(dock, "scene_bb")}})
    data = {"classes": CLASSES, "rows": rows}
    html = FRAG.read_text()
    html = re.sub(r"/\*DATA\*/.*?/\*END\*/", lambda _: "/*DATA*/" + json.dumps(data, separators=(",", ":")) + "/*END*/", html, flags=re.S)
    FRAG.write_text(html)
    for r in rows:
        print(r["label"], "PDB unread", sum(r["pdb"].values()), "/", r["n"], r["pdb"], "| other", {k: v and v["k"] for k, v in r["other"].items()})


if __name__ == "__main__":
    main()
