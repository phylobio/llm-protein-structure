"""Data for blog/figs/app_angles.html: next-residue psi error when the structure is written as a table of backbone
angles (results/a, fmt "angles"), by model, with the nearest-neighbour baseline. Free.

Definitions follow blog/build/psi.py: an unparsed reply counts as 180 degrees, the estimate is the median over all
cuts, the interval a 95% bootstrap over proteins; all 90 proteins.

    uv run python blog/build/app_angles.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from structure_probe import formats, probe
from structure_probe.structure import posed

RNG = np.random.default_rng(0)
FIG = Path("blog/figs/app_angles.html")
MODELS = [("Anthropic", "claude-fable-5-2", "Fable 5.2", "fable"), ("Anthropic", "claude-opus-5-5", "Opus 5.5", "opus55"),
          ("Anthropic", "claude-opus-5", "Opus 5", "opus5"), ("Anthropic", "claude-opus-4-8", "Opus 4.8", "opus48"),
          ("Anthropic", "claude-opus-4-7", "Opus 4.7", "opus47"), ("OpenAI", "gpt-6.2-astra", "GPT-6.2 Astra", "astra"), ("OpenAI", "gpt-6.2-sol", "GPT-6.2 Sol", "gpt"),
          ("Google", "gemini-4-carbon-or", "Gemini 4 Carbon", "carbon"), ("Google", "gemini-4-neon-or", "Gemini 4 Neon", "neon"),
          ("Meta", "muse-spark-1.3", "Muse Spark 1.3", "muse"), ("Open-weight", "kimi-k3p1-pro", "Kimi K3.1 Pro", "kimi")]


def ci(g: pd.DataFrame, col: str, n: int = 2000) -> list:
    groups = [v[col].to_numpy(float) for _, v in g.groupby("pdb")]
    est = np.median(np.concatenate(groups))
    boot = [np.median(np.concatenate([groups[i] for i in RNG.integers(0, len(groups), len(groups))])) for _ in range(n)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return [round(float(est), 1), round(float(lo), 1), round(float(hi), 1)]


def snippet() -> dict:
    """The end of an angle-table prompt (crambin, cut before residue 23): the header, the last full row, and the open
    row the model completes; the first value it writes is psi."""
    s = probe.structures().set_index("pdb").loc["1CRN"].copy()
    s["pdb"] = "1CRN"
    lines = formats.write(posed(probe.chain_of(s), probe.pose_seed("1CRN")), 22, "angles").splitlines()
    head = [ln for ln in lines if ln.startswith("res ")][0]
    assert head.split()[2:5] == ["phi", "N-CA-C", "psi"], head
    assert len(lines[-1].split()) == 4, lines[-1]  # res, aa, phi, N-CA-C: psi comes next
    return {"head": head, "rows": lines[-2:]}


a = pd.read_csv("results/a/scored.tsv", sep="\t")
a["psi"] = a.psi_err.fillna(180.0)
base = a.drop_duplicates(["pdb", "k"])
data = {"base": ci(base, "knn_psi_err"), "n": int(base.pdb.nunique()), "cuts": len(base), "snip": snippet(), "models": []}
for lab, m, name, var in MODELS:
    sel = a[(a.model == m) & (a.fmt == "angles")]
    assert len(sel) == len(base), (m, len(sel))
    data["models"].append({"lab": lab, "name": name, "var": var, "est": ci(sel, "psi"), "unp": int(sel.psi_err.isna().sum())})

html = FIG.read_text()
start = html.find("const DATA = ")
end = html.find(";\n", start)
assert start > 0
FIG.write_text(html[:start] + "const DATA = " + json.dumps(data, separators=(",", ":")) + html[end:])
for x in data["models"]:
    print(f"{x['name']:16s} {x['est']} unparsed {x['unp']}")
print("baseline", data["base"], data["n"], data["cuts"])
