"""Experiment A at higher effort: median psi error (an unparsed reply counts as 180, as in the figures) on the
41 new proteins, PDB only, low (results/a) vs medium and high (results/a_effort). Run score.py on
results/a_effort first. Free.

    uv run python scripts/analysis/effort_a_table.py
"""

import json
from pathlib import Path

import pandas as pd

from structure_probe import probe

BASES = ("claude-fable-5-2", "claude-opus-5-5", "gpt-6.2-sol")
new = set(probe.structures().query("tier == 'recent'").pdb) | set(probe.more_new().pdb)
low = pd.read_csv("results/a/scored.tsv", sep="\t")
low = low[low.model.isin(BASES) & (low.fmt == "pdb") & (low.frame == "moved") & low.pdb.isin(new)]
hi = pd.read_csv("results/a_effort/scored.tsv", sep="\t")
df = pd.concat([low, hi])
df["base"] = df.model.map(lambda m: next(b for b in BASES if m.startswith(b)))
df["effort"] = df.model.map(lambda m: "low" if m in BASES else m.rsplit("-", 1)[1])
df["psi"] = df.psi_err.fillna(180.0)
reason = {}
for p in list(Path("results/a_effort").glob("*.jsonl")) + [Path(f"results/a/{b}.jsonl") for b in BASES]:
    for r in map(json.loads, p.open()):
        if "usage" in r and r.get("fmt") == "pdb" and r["pdb"] in new and r.get("frame", "moved") == "moved":
            u = r["usage"]
            d = u.get("output_tokens_details") or u.get("completion_tokens_details") or {}
            reason[(r["model"], r["id"])] = d.get("reasoning_tokens", d.get("thinking_tokens"))
rs = pd.DataFrame([{"model": m, "reasoning": v} for (m, _), v in reason.items()])
t = df.groupby(["base", "effort"]).agg(n=("psi", "size"), parsed=("parsed", "mean"), psi_median=("psi", "median"),
                                        psi_parsed_median=("psi_err", "median"), knn_psi=("knn_psi_err", "median"),
                                        truncated=("stop", lambda s: s.isin(["max_tokens", "length", "max_output_tokens"]).sum()),
                                        refusal=("stop", lambda s: (s == "refusal").sum()))
t = t.join(rs.assign(base=rs.model.map(lambda m: next(b for b in BASES if m.startswith(b))),
                     effort=rs.model.map(lambda m: "low" if m in BASES else m.rsplit("-", 1)[1]))
           .groupby(["base", "effort"]).reasoning.median().rename("reasoning_median"))
pd.set_option("display.width", 200)
print(t.round(2).to_string())
