"""Old dimers the models may have seen, for the docking memory control -> data/dimers_old.tsv. Free.

Same filters as 05_dimers.py (X-ray at 2.8 A or better, exactly two protein chains in the deposited
model, each 50-250 residues, at least 10 C-alpha pairs within 8 A), two tiers of about 20:
- famous: classic complexes from protein-docking benchmarks that pass the filters, then dimers
  released before 2010 whose two chains each have 100+ PDB entries at 95% identity (heavily studied);
- obscure: released 2018-2021, each chain in at most 2 PDB entries at 50% identity (published once).
One per family: a candidate is skipped if either chain shares many 3-mers with a chain already kept.

    uv run python scripts/data/06_old_dimers.py
"""

import json
import random
import sys

import numpy as np
import pandas as pd

from structure_probe.rcsb import download, get, relatives, terminal

sys.path.insert(0, "scripts/data")
from importlib import import_module  # noqa: E402

chains = import_module("05_dimers").chains

N, SEED = 20, 0
CLASSIC = ["2PTC", "1CGI", "1PPF", "1TGS", "1AVX", "1AY7", "1BRS", "1B27", "1CHO", "1ACB", "1UGH", "1EMV", "1BVN", "1DFJ",
           "1E6E", "1EAW", "1F34", "1JTG", "1MAH", "1OPH", "1R0R", "2SIC", "2SNI", "1YVB", "1Z0K", "2B42", "2OOB", "1GCQ"]


def candidates(date_from: str, date_to: str) -> list[str]:
    out = []
    for n in (1, 2):
        q = {"query": {"type": "group", "logical_operator": "and", "nodes": [
            terminal("rcsb_accession_info.initial_release_date", "range", {"from": date_from, "to": date_to}),
            terminal("exptl.method", "exact_match", "X-RAY DIFFRACTION"),
            terminal("rcsb_entry_info.resolution_combined", "less_or_equal", 2.8),
            terminal("rcsb_entry_info.polymer_entity_count_protein", "equals", n),
            terminal("rcsb_entry_info.polymer_entity_count", "equals", n),
            terminal("rcsb_entry_info.deposited_polymer_entity_instance_count", "equals", 2)]},
            "return_type": "entry", "request_options": {"paginate": {"start": 0, "rows": 10000}}}
        body = get("https://search.rcsb.org/rcsbsearch/v2/query", q)
        out += [h["identifier"] for h in json.loads(body)["result_set"]] if body else []
    return sorted(set(out))


def kmers(s: str) -> set[str]:
    return {s[i:i + 3] for i in range(len(s) - 2)}


def check(pdb: str):
    if not download(pdb):
        return None
    try:
        cs = chains(pdb)
    except Exception:
        return None
    if len(cs) != 2 or not all(50 <= len(c[1]) <= 250 for c in cs):
        return None
    if int((np.linalg.norm(cs[0][2][:, 1][:, None] - cs[1][2][:, 1][None], axis=-1) < 8).sum()) < 10:
        return None
    return cs


kept: list[set[str]] = []


def new_family(cs) -> bool:
    ks = [kmers(c[1]) for c in cs]
    return not any(len(k & o) / max(1, min(len(k), len(o))) > 0.3 for k in ks for o in kept)


def add(rows, pdb, tier, cs, rel):
    kept.extend(kmers(c[1]) for c in cs)
    kind = "homo" if cs[0][1] == cs[1][1] or len(kmers(cs[0][1]) & kmers(cs[1][1])) > 0.8 * len(kmers(cs[0][1])) else "hetero"
    rows.append({"pdb": pdb, "tier": tier, "kind": kind, "chain_a": cs[0][0], "chain_b": cs[1][0], "len_a": len(cs[0][1]),
                 "len_b": len(cs[1][1]), "relatives_a": rel[0], "relatives_b": rel[1], "seq_a": cs[0][1], "seq_b": cs[1][1]})
    print(tier, pdb, kind, len(cs[0][1]), len(cs[1][1]), rel, flush=True)


if __name__ == "__main__":
    rows: list[dict] = []
    rng = random.Random(SEED)
    for pdb in CLASSIC:
        cs = check(pdb)
        if cs and new_family(cs):
            add(rows, pdb, "famous", cs, [relatives(c[1], 0.95) for c in cs])
        else:
            print("classic skipped", pdb, flush=True)
    pool = candidates("1990-01-01", "2009-12-31")
    rng.shuffle(pool)
    for pdb in pool:
        if sum(r["tier"] == "famous" for r in rows) >= N:
            break
        cs = check(pdb)
        if not cs or not new_family(cs):
            continue
        rel = [relatives(c[1], 0.95) for c in cs]
        if min(rel) >= 100:
            add(rows, pdb, "famous", cs, rel)
    pool = candidates("2018-01-01", "2021-12-31")
    rng.shuffle(pool)
    for pdb in pool:
        if sum(r["tier"] == "obscure" for r in rows) >= N:
            break
        cs = check(pdb)
        if not cs or not new_family(cs):
            continue
        rel = [relatives(c[1], 0.5) for c in cs]
        if max(rel) <= 2:
            add(rows, pdb, "obscure", cs, rel)
    df = pd.DataFrame(rows)
    df.to_csv("data/dimers_old.tsv", sep="\t", index=False)
    print(df.groupby(["tier", "kind"]).size().to_string())
