"""Data for blog/figs/app_conformers.html: two conformers of one protein (60 pairs, PDB, each rotated on its own);
"which of residues B and C is closer to A?" questions whose answer flips between the conformers. Told to answer at a
glance (results/l2_b) or allowed to calculate (results/l2). Free.

Scoring follows scripts/analysis/score_l2.py (results/<dir>/scored.tsv). Two counts, as in scripts/figures/fig_l2.py
and the appendix text: the share of flip answers right (chance 50%), and the share of flip questions right in both
conformers (chance 25%); 95% bootstrap interval over protein pairs. Tokens: the median output per prompt as billed
(reasoning included); the answers alone (26 numbers as JSON at a glance) take about 185.

    uv run python blog/build/app_conformers.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

RNG = np.random.default_rng(0)
FIG = Path("blog/figs/app_conformers.html")
MODELS = [("claude-fable-5-2", "Fable 5.2", "fable"), ("claude-opus-5-5", "Opus 5.5", "opus55"), ("gpt-6.2-sol", "GPT-6.2 Sol", "gpt"),
          ("gemini-4-carbon-or", "Gemini 4 Carbon", "carbon"), ("muse-spark-1.3", "Muse Spark 1.3", "muse")]
PARTS = [("glance", "l2_b"), ("calc", "l2")]


def share_ci(g: pd.DataFrame, n: int = 2000) -> list:
    by = [v.correct.to_numpy(float) for _, v in g.groupby("pair")]
    boot = [np.concatenate([by[i] for i in RNG.integers(0, len(by), len(by))]).mean() for _ in range(n)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return [round(float(np.concatenate(by).mean()), 3), round(float(lo), 3), round(float(hi), 3)]


def out_tokens(d: str, m: str) -> int:
    t = []
    for line in open(f"results/{d}/{m}.jsonl"):
        r = json.loads(line)
        if "error" in r or r["fmt"] != "pdb":
            continue
        u = r.get("usage") or {}
        t.append(u.get("output_tokens") or u.get("completion_tokens"))
    return int(np.median(t))


data = {"models": [], "n": {}}
for part, d in PARTS:
    s = pd.read_csv(f"results/{d}/scored.tsv", sep="\t")
    s = s[(s.fmt == "pdb") & (s.kind == "flip")]
    data["n"][part] = {"pairs": int(s.pair.nunique()), "per_conf": int(s.groupby(["model", "pair", "conf"]).size().max())}
    for m, name, var in MODELS:
        row = next((x for x in data["models"] if x["name"] == name), None)
        if row is None:
            row = {"name": name, "var": var, "each": {}, "both": {}, "tok": {}}
            data["models"].append(row)
        sel = s[s.model == m]
        assert sel.pair.nunique() == data["n"][part]["pairs"], (m, d)
        row["each"][part] = share_ci(sel)
        row["both"][part] = share_ci(sel.groupby(["pair", "q"]).correct.all().reset_index())
        row["tok"][part] = out_tokens(d, m)

html = FIG.read_text()
start = html.find("const DATA = ")
end = html.find(";\n", start)
assert start > 0
FIG.write_text(html[:start] + "const DATA = " + json.dumps(data, separators=(",", ":")) + html[end:])
for r in data["models"]:
    print(f"{r['name']:16s} each {r['each']} both {r['both']} tokens {r['tok']}")
print(data["n"])
