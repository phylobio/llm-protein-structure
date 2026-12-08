"""Tables for the effort sweep and the prompt-hint condition. Free; run score_dock.py on results/dock_effort
(and score.py on results/a_effort) first.

Docking: share acceptable (DockQ >= 0.23) per tier and contact count, pdb_pose, for low (results/dock_old,
results/dock_pose), medium, high, and the hint prompt at low. A refusal, a policy block (an error record
that never succeeded), or a reply cut at the limit counts as a failure (DockQ 0), as score_dock does for a
reply with no placement. Also: median reasoning tokens per reply, refusals and blocks per model key.

    uv run python scripts/analysis/effort_tables.py
"""

import json
import re
from pathlib import Path

import pandas as pd

BASES = ("claude-fable-5-2", "claude-opus-5-5", "gpt-6.2-sol")
POLICY = re.compile(r"refus|polic|safety|flag|moderat|content.filter|biolog|invalid_prompt|violat|harm", re.I)


def base_effort(model: str) -> tuple[str, str]:
    for b in BASES:
        if model == b:
            return b, "low"
        if model.startswith(b + "-"):
            return b, model[len(b) + 1:]
    return model, "?"


def records(paths) -> pd.DataFrame:
    """One row per (model, id): its last successful record, else its last error."""
    rows = {}
    for p in paths:
        for r in map(json.loads, Path(p).open()):
            k = (r["model"], r["id"])
            if "error" not in r or k not in rows or "error" in rows[k]:
                rows[k] = r
    out = []
    for (m, i), r in rows.items():
        u = r.get("usage") or {}
        det = u.get("output_tokens_details") or u.get("completion_tokens_details") or {}
        reason = det.get("reasoning_tokens", det.get("thinking_tokens"))
        out.append({"model": m, "id": i, "fmt": r.get("fmt"), "pdb": r.get("pdb"), "hints_n": r.get("hints_n"),
                    "stop": r.get("stop"), "error": r.get("error"), "detail": r.get("detail"),
                    "out_tokens": u.get("output_tokens") or u.get("completion_tokens"), "reasoning": reason})
    return pd.DataFrame(out)


def condition(model: str, fmt: str) -> tuple[str, str]:
    b, e = base_effort(model)
    return b, ("low+hint" if fmt.endswith("_hint") else e)


if __name__ == "__main__":
    pd.set_option("display.width", 220)
    scored = []
    for d in ("results/dock_old", "results/dock_pose", "results/dock_effort"):
        s = pd.read_csv(f"{d}/scored.tsv", sep="\t")
        s = s[s.fmt.isin(["pdb_pose", "pdb_pose_hint"]) & s.model.map(lambda m: base_effort(m)[0] in BASES)]
        s["src"] = d
        scored.append(s)
    sc = pd.concat(scored)
    sc = sc[~((sc.src != "results/dock_effort") & ~sc.model.isin(BASES))]  # low = the original model keys
    recs = records([p for d in ("results/dock_old", "results/dock_pose", "results/dock_effort") for p in Path(d).glob("*.jsonl")])
    recs = recs[recs.fmt.isin(["pdb_pose", "pdb_pose_hint"]) & recs.model.map(lambda m: base_effort(m)[0] in BASES)]
    # failures that score_dock skips: error records that never succeeded
    errs = recs[recs.error.notna()]
    tier = {r.pdb: r.tier for r in pd.read_csv("data/dimers_old.tsv", sep="\t").itertuples()}
    extra = pd.DataFrame([{"model": r.model, "pdb": r.pdb, "fmt": r.fmt, "hints_n": r.hints_n, "tier": tier.get(r.pdb, "new"),
                           "dockq": 0.0, "placed": False} for r in errs.itertuples()])
    allsc = pd.concat([sc, extra], ignore_index=True) if len(extra) else sc
    allsc[["base", "cond"]] = allsc.apply(lambda r: pd.Series(condition(r.model, r.fmt)), axis=1)
    allsc = allsc[allsc.hints_n.isin([0, 1, 4])]
    allsc["hints_n"] = allsc.hints_n.astype(int)
    allsc["ok"] = allsc.dockq >= 0.23
    t = allsc.pivot_table(index=["base", "tier"], columns=["hints_n", "cond"], values="ok", aggfunc="mean")
    n = allsc.pivot_table(index=["base", "tier"], columns=["hints_n", "cond"], values="ok", aggfunc="count")
    order = pd.MultiIndex.from_tuples([(h, c) for h in (0, 1, 4) for c in ("low", "low+hint", "medium", "high") if (h, c) in t.columns])
    print("Docking, pdb_pose, % acceptable (DockQ >= 0.23); columns: contacts, condition\n")
    print((100 * t.reindex(columns=order)).round(0).to_string())
    print("\nn per cell\n" + n.reindex(columns=order).to_string())
    print("\nMean DockQ\n" + allsc.pivot_table(index=["base", "tier"], columns=["hints_n", "cond"], values="dockq", aggfunc="mean").reindex(columns=order).round(3).to_string())

    recs["base"], recs["cond"] = zip(*[condition(m, f) for m, f in zip(recs.model, recs.fmt)])
    ok = recs[recs.error.isna()]
    print("\nDocking, median reasoning tokens per reply (median output tokens)")
    print(ok.groupby(["base", "cond"]).agg(reasoning=("reasoning", "median"), out=("out_tokens", "median"), n=("id", "count")).to_string())
    print("\nRefusals / blocks / truncations per model key (docking, pdb_pose; final state of each case)")
    flag = recs.assign(refusal=recs.stop.eq("refusal"),
                       blocked=recs.error.fillna("").str.contains(POLICY),
                       other_error=recs.error.notna() & ~recs.error.fillna("").str.contains(POLICY),
                       truncated=recs.stop.isin(["max_tokens", "length", "max_output_tokens"]))
    print(flag.groupby(["base", "cond"])[["refusal", "blocked", "other_error", "truncated"]].sum().to_string())
    for r in flag[flag.refusal | flag.blocked].itertuples():
        print(f"  {r.model} {r.id}: {r.stop} {(r.detail or r.error or '')[:200]}")

    # after the reruns of cut replies: Fable high once at 64k (results/dock_effort_64k), then every reply still
    # cut once at the model's maximum (results/dock_effort_maxout); the last attempt counts, a cut at the maximum fails
    after = allsc.set_index(["model", "pdb", "hints_n", "fmt"]).copy()
    print("\nReruns of cut replies (attempts, still cut after them)")
    for d in ("results/dock_effort_64k", "results/dock_effort_maxout"):
        if not Path(f"{d}/scored.tsv").exists():
            continue
        re_ = pd.read_csv(f"{d}/scored.tsv", sep="\t")
        re_["hints_n"] = re_.hints_n.astype(int)
        re_ = re_.set_index(["model", "pdb", "hints_n", "fmt"])
        after.loc[re_.index, "dockq"] = re_.dockq
        rr = records(Path(d).glob("*.jsonl"))
        rr = rr[rr.error.isna()]
        still = rr.stop.isin(["max_tokens", "length", "max_output_tokens"])
        print(f"  {d}: " + ", ".join(f"{m} {n} rerun, {still[rr.model == m].sum()} still cut, median output "
                                     f"{rr[rr.model == m].out_tokens.median():.0f}" for m, n in rr.model.value_counts().items()))
    after = after.reset_index()
    after["ok"] = after.dockq >= 0.23
    ta = after.pivot_table(index=["base", "tier"], columns=["hints_n", "cond"], values="ok", aggfunc="mean")
    print("\nDocking, % acceptable after the reruns (as-run table above)\n")
    print((100 * ta.reindex(columns=order)).round(0).to_string())
