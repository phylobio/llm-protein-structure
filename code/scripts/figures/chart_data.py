"""The rows behind the doc's charts (medians or means with 95% bootstrap CIs over proteins or
pairs) -> results/chart_data.json. Free.

    uv run python scripts/figures/chart_data.py
"""

import json

import numpy as np
import pandas as pd

RNG = np.random.default_rng(0)
NAME = {"claude-fable-5-2": "Fable 5.2", "claude-opus-5-5": "Opus 5.5", "claude-opus-5": "Opus 5", "claude-opus-4-7": "Opus 4.7",
        "claude-opus-4-8": "Opus 4.8", "gemini-4-carbon-or": "Gemini 4 Carbon", "gemini-4-neon-or": "Gemini 4 Neon",
        "gpt-6.2-sol": "GPT-6.2 Sol", "kimi-k3p1-pro": "Kimi K3.1 (chat)", "raw:qwen3p8-2p4t-a95b": "Qwen 3.8",
        "raw:deepseek-v4p1-flash": "DeepSeek V4.1 Flash", "raw:minimax-m3": "MiniMax M3", "raw:kimi-k3p1-pro": "Kimi K3.1",
        "raw:glm-5p3": "GLM-5.3", "raw:nemotron-3-ultra-nvfp4": "Nemotron 3 Ultra", "gpt-6.2-sol+guess": "GPT-6.2 Sol*",
        "claude-opus-5-5-high": "Opus 5.5, effort high"}
LAB = {"claude": "Anthropic", "gemini": "Google", "gpt": "OpenAI", "kimi": "Open-weight, chat", "raw": "Open-weight, plain continuation"}
TIER = {"famous": "famous", "old": "obscure", "recent": "new"}


def lab(m: str) -> str:
    return next(v for k, v in LAB.items() if m.startswith(k))


def ci(g: pd.DataFrame, col: str, stat=np.median, digits: int = 1, by: str = "pdb", n: int = 800) -> tuple:
    groups = [v[col].to_numpy(float) for _, v in g.groupby(by)]
    est = stat(np.concatenate(groups))
    boot = [stat(np.concatenate([groups[i] for i in RNG.integers(0, len(groups), len(groups))])) for _ in range(n)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return round(float(est), digits), round(float(lo), digits), round(float(hi), digits)


out = {}
a = pd.concat([pd.read_csv(f"results/{d}/scored.tsv", sep="\t") for d in ("a", "a_raw")])
o = pd.concat([pd.read_csv(f"results/{d}/scored.tsv", sep="\t") for d in ("a_orig", "a_orig_raw")]).assign(fmt="pdb_orig")
a = pd.concat([a, o])
a["psi"] = a.psi_err.fillna(180.0)
FMT_A = {"pdb": "PDB, rotated", "pdb_orig": "PDB, as filed", "cif": "mmCIF", "table_o": "Coord table + O", "table": "Coord table",
         "angles": "Angle table"}
out["A"] = [dict(model=NAME[m], lab=lab(m), fmt=FMT_A[f], **dict(zip(("med", "lo", "hi"), ci(a[(a.model == m) & (a.fmt == f)], "psi"))))
            for m in NAME if m in set(a.model) for f in FMT_A if ((a.model == m) & (a.fmt == f)).any()]

b = pd.read_csv("results/b/scored.tsv", sep="\t")
g = pd.read_csv("results/b_guess/scored.tsv", sep="\t")
b = pd.concat([b[b.model != "gpt-6.2-sol"], g.assign(model=g.model + "+guess")])
COND_B = {"file_pdb:orig": "PDB, as filed", "file_pdb:moved": "PDB, rotated", "file_cif:orig": "mmCIF, as filed",
          "file_cif:moved": "mmCIF, rotated", "table:moved": "Coord table", "angles:orig": "Angle table"}
out["B"] = [dict(model=NAME[m], cond=COND_B[c], tier=TIER[t],
                 **dict(zip(("mean", "lo", "hi"), ci(b[(b.model == m) & (b.cond == c) & (b.tier == t)], "run_2A", np.mean))))
            for m in ("claude-fable-5-2", "claude-opus-5-5", "gemini-4-carbon-or", "gpt-6.2-sol+guess") for c in COND_B for t in TIER]

first = pd.read_csv("results/c/scored.tsv", sep="\t")
first["tier"] = first.pdb.map(first.dropna(subset=["tier"]).drop_duplicates("pdb").set_index("pdb").tier)
new = pd.read_csv("results/c_new/scored.tsv", sep="\t").assign(tier="recent")
e1, e2 = pd.read_csv("results/c/esmfold.tsv", sep="\t"), pd.read_csv("results/c_new/esmfold.tsv", sep="\t").assign(tier="recent")
c = pd.concat([first[(first.tier == "old") | ~first.model.isin(set(new.model))], new, e1[e1.tier == "old"], e2])
rows = []
for m, nm in (("claude-fable-5-2", "Fable 5.2"), ("claude-opus-5-5", "Opus 5.5"), ("claude-opus-5-5-high", "Opus 5.5, effort high"),
              ("gemini-4-carbon-or", "Gemini 4 Carbon"), ("gpt-6.2-sol", "GPT-6.2 Sol"), ("similar segments", "Baseline: similar segments"),
              ("ideal helix", "Baseline: ideal helix"), ("ESMFold", "ESMFold")):
    base = m in ("similar segments", "ideal helix")
    for seq, sl in ((True, "given the sequence"), (False, "not given the sequence")):
        if m == "ESMFold" and not seq:
            continue
        for t in ("old", "recent"):
            sel = c[(c.model == m) & (c.tier == t) & ((c.seq == seq) | base | (m == "ESMFold"))]
            if len(sel):
                rows.append(dict(model=nm, cond=sl, tier=TIER[t], **dict(zip(("med", "lo", "hi"), ci(sel, "lddt", digits=2)))))
out["C"] = rows

rows = []
for d, part in (("l2", "Working allowed"), ("l2_b", "Asked not to calculate")):
    s = pd.read_csv(f"results/{d}/scored.tsv", sep="\t")
    f = s[s.kind == "flip"].groupby(["model", "fmt", "pair", "q"]).correct.all().reset_index()
    f["v"] = f.correct.astype(float)
    for m in ("claude-fable-5-2", "claude-opus-5-5", "gemini-4-carbon-or", "gpt-6.2-sol"):
        for fm, fl in (("pdb", "PDB"), ("layered", "Layered"), ("layered_contacts", "Layered + contacts"), ("angles", "Angle table"),
                       ("seq", "Sequence only")):
            rows.append(dict(model=NAME[m], part=part, fmt=fl,
                             **dict(zip(("share", "lo", "hi"), ci(f[(f.model == m) & (f.fmt == fm)], "v", np.mean, 2, "pair")))))
out["L2"] = rows
json.dump(out, open("results/chart_data.json", "w"))
print({k: len(v) for k, v in out.items()})
