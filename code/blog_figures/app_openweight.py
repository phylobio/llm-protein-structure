"""Data and fragment for blog/figs/app_openweight.html: next-residue psi error of six open-weight models, as plain
text continuation (no instruction; results/a_raw) and with the instruction the other models get (results/a), in PDB
and mmCIF, with Fable 5.2 and the nearest-neighbour baseline for reference. Free.

Definitions follow blog/build/psi.py: an unparsed reply counts as 180 degrees, the estimate is the median over all
cuts, the interval a 95% bootstrap over proteins. Plain continuation was run on the first 71 proteins, the instructed
runs on all 90; each mark's protein set is stated, and the baseline is given on both sets. GLM 5.3's instructed run was
stopped (results/a_glm_partial, never scored): it is drawn as not run, with what the partial run shows.

    uv run python blog/build/app_openweight.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from dotchart import write

RNG = np.random.default_rng(0)
FIG = Path("blog/figs/app_openweight.html")
OPEN = [("qwen3p8-2p4t-a95b", "Qwen 3.8"), ("deepseek-v4p1-flash", "DeepSeek V4.1 Flash"), ("minimax-m3", "MiniMax M3"),
        ("kimi-k3p1-pro", "Kimi K3.1 Pro"), ("glm-5p3", "GLM 5.3"), ("nemotron-3-ultra-nvfp4", "Nemotron 3 Ultra")]
FMTS = [("pdb", "PDB"), ("cif", "mmCIF")]
# the numbers the appendix text gives (PDB), checked below
TEXT = {"raw": {"Qwen 3.8": 11.6, "DeepSeek V4.1 Flash": 12.4, "MiniMax M3": 15.1, "Kimi K3.1 Pro": 49, "GLM 5.3": 61, "Nemotron 3 Ultra": 67},
        "inst": {"DeepSeek V4.1 Flash": 15.7, "Qwen 3.8": 16.8, "MiniMax M3": 37, "Nemotron 3 Ultra": 71, "Kimi K3.1 Pro": 85}}


def ci(g: pd.DataFrame, col: str, n: int = 2000) -> list:
    groups = [v[col].to_numpy(float) for _, v in g.groupby("pdb")]
    est = np.median(np.concatenate(groups))
    boot = [np.median(np.concatenate([groups[i] for i in RNG.integers(0, len(groups), len(groups))])) for _ in range(n)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return [round(float(est), 1), round(float(lo), 1), round(float(hi), 1)]


a = pd.read_csv("results/a/scored.tsv", sep="\t")
r = pd.read_csv("results/a_raw/scored.tsv", sep="\t")
for d in (a, r):
    d["psi"] = d.psi_err.fillna(180.0)
base_a, base_r = a.drop_duplicates(["pdb", "k"]), r.drop_duplicates(["pdb", "k"])
chk = base_r.merge(base_a, on=["pdb", "k"])
assert len(chk) == len(base_r) and np.allclose(chk.knn_psi_err_x, chk.knn_psi_err_y)  # same baseline, raw set is a subset

data = {"fmts": FMTS, "n": {"inst": int(base_a.pdb.nunique()), "raw": int(base_r.pdb.nunique())},
        "cuts": {"inst": len(base_a), "raw": len(base_r)},
        "base": {"inst": ci(base_a, "knn_psi_err"), "raw": ci(base_r, "knn_psi_err")}, "models": []}
fab = a[a.model == "claude-fable-5-2"]
data["ref"] = {"name": "Fable 5.2", "est": {f: ci(fab[fab.fmt == f], "psi") for f, _ in FMTS}}
for m, name in OPEN:
    row = {"name": name, "raw": {}, "inst": {}, "unp": {"raw": {}, "inst": {}}}
    for f, _ in FMTS:
        sr = r[(r.model == "raw:" + m) & (r.fmt == f)]
        assert len(sr) == len(base_r), (m, f, len(sr))
        row["raw"][f] = ci(sr, "psi")
        row["unp"]["raw"][f] = int(sr.psi_err.isna().sum())
        si = a[(a.model == m) & (a.fmt == f)]
        if len(si):
            assert len(si) == len(base_a), (m, f, len(si))
            row["inst"][f] = ci(si, "psi")
            row["unp"]["inst"][f] = int(si.psi_err.isna().sum())
    if not row["inst"]:
        row["inst"] = None
    data["models"].append(row)
data["models"].sort(key=lambda x: x["raw"]["pdb"][0])

# GLM 5.3 instructed: stopped early; what the partial run shows
recs = [json.loads(line) for line in open("results/a_glm_partial/glm-5p3.jsonl")]
recs = [x for x in recs if "error" not in x]
cut = [x for x in recs if x["stop"] == "length" and not x.get("text")]
data["glm"] = {"replies": len(recs), "proteins": len({x["pdb"] for x in recs}), "cut": len(cut),
               "limit": max(x["usage"]["completion_tokens"] for x in cut)}

for kind in ("raw", "inst"):
    for name, want in TEXT[kind].items():
        got = next(x for x in data["models"] if x["name"] == name)[kind]["pdb"][0]
        if abs(got - want) > (0.05 if want < 20 else 0.5):
            print(f"differs from the appendix text: {kind} {name} PDB {got} (text {want})")

rows = [{"label": "Fable 5.2", "color": "fable", "vals": [None, data["ref"]["est"]["pdb"]], "bold": True}]
for x in data["models"]:
    rows.append({"label": x["name"], "color": "kimi", "vals": [x["raw"]["pdb"], x["inst"] and x["inst"]["pdb"]]})
g = data["glm"]
write("app_openweight",
      "<span><b>Continuing the file as in pretraining helps, but no open-weight model beats the baseline</b></span>"
      "<span>Error in the next residue's ψ angle, PDB, lower is better</span>",
      f"Plain continuation: the cut file alone, continued as plain text, as in pretraining (first {data['n']['raw']} proteins). With the instruction: the same "
      f"instruction every other model gets (all {data['n']['inst']} proteins); Fable 5.2 for reference. Median over three cuts per "
      "protein with a 95% interval. Dashed: the fragment baseline on each set; faded: not clearly better than it. Arrows: beyond "
      f"30°, value given. mmCIF gives the same picture. GLM 5.3 with the instruction was stopped after {g['proteins']} proteins: a "
      f"thinking-only model, it used up its {g['limit']:,}-token output before answering in {g['cut']} of {g['replies']} replies.",
      {"cols": [{"title": "Plain continuation", "base": data["base"]["raw"]},
                {"title": "With the instruction", "base": data["base"]["inst"]}],
       "rows": rows, "left": 150, "rowh": 26, "xmax": 30, "ticks": [0, 5, 10, 15, 20, 25, 30]})
for x in data["models"]:
    print(f"{x['name']:20s}", {f: (x["raw"][f], x["inst"] and x["inst"][f]) for f, _ in FMTS})
print("Fable", data["ref"], "baseline", data["base"], data["n"], "GLM partial", data["glm"])
