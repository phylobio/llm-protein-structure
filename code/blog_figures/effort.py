"""Data for blog/figs/effort.html: reasoning effort helps docking but hurts the next residue. Free.

Docking: chain B moved off chain A, the model answers with the rigid move R, t (fmt pdb_pose), 1 or 4 true
contacts, at low / medium / high effort; share acceptable (DockQ >= 0.23). The table is
scripts/analysis/effort_tables.py's final one (after the reruns of cut replies: a reply cut at our limit is rerun
once at the model's maximum, the last attempt counts, still cut at the maximum is a failure); its logic is
replicated in dock() and asserted against the reference numbers. Solver: the contacts-only solver
(results/dock/hint_solver.tsv, mean share acceptable, as in blog/build/contacts.py).
Next residue: median psi error on the 123 new-protein cases, PDB, an unparsed reply counted as 180
(scripts/analysis/effort_a_table.py), low from results/a, medium/high from results/a_effort; baseline =
nearest known fragment (knn_psi_err).

    uv run python blog/build/effort.py
"""

import importlib.util
import json
import re
from pathlib import Path

import pandas as pd

from structure_probe import probe

FRAG = Path("blog/figs/effort.html")
spec = importlib.util.spec_from_file_location("effort_tables", "scripts/analysis/effort_tables.py")
et = importlib.util.module_from_spec(spec)
spec.loader.exec_module(et)

MODELS = [("claude-fable-5-2", "Fable 5.2", "fable"), ("claude-opus-5-5", "Opus 5.5", "opus55"), ("gpt-6.2-sol", "GPT-6.2 Sol", "gpt")]
EFFORTS = ["low", "medium", "high"]
CUT = ["max_tokens", "length", "max_output_tokens"]
DIRS = ("results/dock_old", "results/dock_pose", "results/dock_effort")
RERUNS = ("results/dock_effort_64k", "results/dock_effort_maxout")

# scripts/analysis/effort_tables.py, final table after the reruns (% acceptable, rounded)
REF = {("claude-fable-5-2", "famous"): {(0, "low"): 50, (0, "low+hint"): 60, (1, "low"): 25, (1, "low+hint"): 50, (1, "medium"): 55,
                                        (1, "high"): 65, (4, "low"): 100, (4, "medium"): 95, (4, "high"): 95},
       ("claude-fable-5-2", "obscure"): {(1, "low"): 10, (1, "low+hint"): 5, (1, "medium"): 5, (1, "high"): 40,
                                         (4, "low"): 85, (4, "medium"): 90, (4, "high"): 100},
       ("claude-fable-5-2", "new"): {(1, "low"): 7, (1, "low+hint"): 9, (1, "medium"): 14, (1, "high"): 43,
                                     (4, "low"): 89, (4, "medium"): 89, (4, "high"): 93},
       ("claude-opus-5-5", "new"): {(1, "low"): 7, (1, "low+hint"): 2, (1, "medium"): 25, (1, "high"): 30,
                                    (4, "low"): 25, (4, "medium"): 82, (4, "high"): 93},
       ("gpt-6.2-sol", "new"): {(1, "low"): 14, (1, "low+hint"): 23, (1, "medium"): 25, (1, "high"): 39,
                                (4, "low"): 84, (4, "medium"): 91, (4, "high"): 93},
       ("claude-opus-5-5", "famous"): {(1, "low"): 15, (1, "low+hint"): 20, (1, "medium"): 40, (1, "high"): 65},
       ("gpt-6.2-sol", "famous"): {(1, "low"): 10, (1, "low+hint"): 5, (1, "medium"): 50, (1, "high"): 55}}


def dock() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per case (model, pdb, hints_n, fmt): final DockQ after the reruns, as effort_tables.py computes it; and the
    final record per case (latest finished attempt) with its token usage."""
    base_effort, condition, BASES = et.base_effort, et.condition, et.BASES
    scored = []
    for d in DIRS:
        s = pd.read_csv(f"{d}/scored.tsv", sep="\t")
        s = s[s.fmt.isin(["pdb_pose", "pdb_pose_hint"]) & s.model.map(lambda m: base_effort(m)[0] in BASES)]
        s["src"] = d
        scored.append(s)
    sc = pd.concat(scored)
    sc = sc[~((sc.src != "results/dock_effort") & ~sc.model.isin(BASES))]
    recs = et.records([p for d in DIRS for p in Path(d).glob("*.jsonl")])
    recs = recs[recs.fmt.isin(["pdb_pose", "pdb_pose_hint"]) & recs.model.map(lambda m: base_effort(m)[0] in BASES)]
    errs = recs[recs.error.notna()]
    tier = {r.pdb: r.tier for r in pd.read_csv("data/dimers_old.tsv", sep="\t").itertuples()}
    extra = pd.DataFrame([{"model": r.model, "pdb": r.pdb, "fmt": r.fmt, "hints_n": r.hints_n, "tier": tier.get(r.pdb, "new"),
                           "dockq": 0.0, "placed": False} for r in errs.itertuples()])
    allsc = pd.concat([sc, extra], ignore_index=True) if len(extra) else sc
    allsc[["base", "cond"]] = allsc.apply(lambda r: pd.Series(condition(r.model, r.fmt)), axis=1)
    allsc = allsc[allsc.hints_n.isin([0, 1, 4])]
    allsc["hints_n"] = allsc.hints_n.astype(int)
    after = allsc.set_index(["model", "pdb", "hints_n", "fmt"]).copy()
    for d in RERUNS:
        re_ = pd.read_csv(f"{d}/scored.tsv", sep="\t")
        re_["hints_n"] = re_.hints_n.astype(int)
        re_ = re_.set_index(["model", "pdb", "hints_n", "fmt"])
        after.loc[re_.index, "dockq"] = re_.dockq
    after = after.reset_index()
    after["ok"] = after.dockq >= 0.23
    assert not after.duplicated(["model", "pdb", "hints_n", "fmt"]).any()
    # final record per case: records() keeps the last finished one, reruns read last
    fin = et.records([p for d in DIRS + RERUNS for p in Path(d).glob("*.jsonl")])
    fin = fin[fin.fmt.isin(["pdb_pose", "pdb_pose_hint"])]
    fin["hints_n"] = fin.hints_n.astype(int)
    tok = after.drop(columns=["out_tokens", "stop"], errors="ignore").merge(fin[["model", "pdb", "hints_n", "fmt", "out_tokens", "reasoning", "stop"]], on=["model", "pdb", "hints_n", "fmt"], how="left")
    assert len(tok) == len(after)
    return after, tok


def check(after: pd.DataFrame) -> None:
    t = after.groupby(["base", "tier", "hints_n", "cond"]).ok.mean().mul(100).round(0)
    for (b, tr), cells in REF.items():
        for (h, c), v in cells.items():
            assert t[(b, tr, h, c)] == v, (b, tr, h, c, t[(b, tr, h, c)], v)


def cell(g: pd.DataFrame) -> dict:
    ok = int(g.ok.sum())
    return {"pct": round(100 * ok / len(g), 3), "ok": ok, "n": len(g), "tok": int(g.out_tokens.median()),
            "cut": int(g.stop.isin(CUT).sum())}


def nextres() -> dict:
    bases = [m for m, _, _ in MODELS]
    new = set(probe.structures().query("tier == 'recent'").pdb) | set(probe.more_new().pdb)
    low = pd.read_csv("results/a/scored.tsv", sep="\t")
    low = low[low.model.isin(bases) & (low.fmt == "pdb") & (low.frame == "moved") & low.pdb.isin(new)]
    hi = pd.read_csv("results/a_effort/scored.tsv", sep="\t")
    df = pd.concat([low, hi])
    df["base"] = df.model.map(lambda m: next(b for b in bases if m.startswith(b)))
    df["effort"] = df.model.map(lambda m: "low" if m in bases else m.rsplit("-", 1)[1])
    df["psi"] = df.psi_err.fillna(180.0)
    toks = {}
    for p in list(Path("results/a_effort").glob("*.jsonl")) + [Path(f"results/a/{b}.jsonl") for b in bases]:
        for r in map(json.loads, p.open()):
            if "usage" in r and r.get("fmt") == "pdb" and r["pdb"] in new and r.get("frame", "moved") == "moved":
                u = r["usage"]
                toks[(r["model"], r["id"])] = u.get("output_tokens") or u.get("completion_tokens")
    tk = pd.DataFrame([{"model": m, "tok": v} for (m, _), v in toks.items()]).groupby("model").tok.median()
    rows = []
    for m, label, key in MODELS:
        cells = []
        for e in EFFORTS:
            g = df[(df.base == m) & (df.effort == e)]
            assert len(g) == 123, (m, e, len(g))
            cells.append({"median": round(float(g.psi.median()), 3), "n": len(g), "unparsed": int(g.psi_err.isna().sum()),
                          "tok": int(tk[m if e == "low" else f"{m}-{e}"])})
        rows.append({"label": label, "key": key, "cells": cells})
    b = df.drop_duplicates(["pdb", "k"])
    assert len(b) == 123
    return {"rows": rows, "baseline": round(float(b.knn_psi_err.median()), 2)}


def main():
    after, tok = dock()
    check(after)
    new = tok[tok.tier == "new"]
    sol = pd.read_csv("results/dock/hint_solver.tsv", sep="\t")
    s = sol.groupby("hints_n").acceptable.mean()
    dockd = {"hints": [1, 4], "rows": [], "solver": {"n": int(sol.pdb.nunique()), "pct": [round(100 * float(s[h]), 3) for h in (1, 4)]},
             "hint": []}
    for m, label, key in MODELS:
        dockd["rows"].append({"label": label, "key": key, "cells": [[cell(new[(new.base == m) & (new.hints_n == h) & (new.cond == e)]) for e in EFFORTS]
                                                                    for h in (1, 4)]})
        dockd["hint"].append([cell(new[(new.base == m) & (new.hints_n == h) & (new.cond == "low+hint")]) if h == 1 else None for h in (1, 4)])
    data = {"dock": dockd, "next": nextres()}
    html = FRAG.read_text()
    html = re.sub(r"/\*DATA\*/.*?/\*END\*/", lambda _: "/*DATA*/" + json.dumps(data, separators=(",", ":")) + "/*END*/", html, flags=re.S)
    FRAG.write_text(html)
    for r in dockd["rows"]:
        for h, cs in zip((1, 4), r["cells"]):
            print("dock new", r["label"], f"{h}c", [f'{c["ok"]}/{c["n"]}={c["pct"]:.0f}% tok {c["tok"]} cut {c["cut"]}' for c in cs])
    print("solver", dockd["solver"])
    for r in data["next"]["rows"]:
        print("next", r["label"], [(c["median"], c["tok"]) for c in r["cells"]])
    print("baseline", data["next"]["baseline"])


if __name__ == "__main__":
    main()
