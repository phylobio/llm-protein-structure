"""More new proteins, released after the models' cutoff -> data/recent_more.tsv. Free.

RCSB entries released from 2026-08-01 to today: X-ray, resolution 2.5 A or better, at least one
protein entity (ligands and other chains allowed; the first protein chain is used), a gap-free
chain of 60-150 standard residues, not a design; with no
PDB entry released before 2026-07-01 at 50% sequence identity or more. One entry per 50%-identity
cluster among themselves. Entries already in data/structures.tsv keep their place.

    uv run python scripts/data/03_recent_more.py
"""

import json

import pandas as pd

from structure_probe.rcsb import entry_info, get, row, terminal

CUTOFF, RELEASED_FROM = "2026-07-01", "2026-08-01"


def candidates() -> list[str]:
    q = {"query": {"type": "group", "logical_operator": "and", "nodes": [
        terminal("rcsb_accession_info.initial_release_date", "greater_or_equal", RELEASED_FROM),
        terminal("exptl.method", "exact_match", "X-RAY DIFFRACTION"),
        terminal("rcsb_entry_info.resolution_combined", "less_or_equal", 2.5),
        terminal("rcsb_entry_info.polymer_entity_count_protein", "greater_or_equal", 1),
        terminal("entity_poly.rcsb_sample_sequence_length", "range", {"from": 60, "to": 170}),
    ]}, "return_type": "entry", "request_options": {"paginate": {"start": 0, "rows": 10000}}}
    return sorted(h["identifier"] for h in json.loads(get("https://search.rcsb.org/rcsbsearch/v2/query", q))["result_set"])


def earlier_relatives(seq: str) -> int:
    """PDB entries released before the cutoff with a chain at >= 50% identity to seq."""
    q = {"query": {"type": "group", "logical_operator": "and", "nodes": [
        {"type": "terminal", "service": "sequence", "parameters": {
            "evalue_cutoff": 1e-3, "identity_cutoff": 0.5, "sequence_type": "protein", "value": seq}},
        terminal("rcsb_accession_info.initial_release_date", "less", CUTOFF)]},
        "return_type": "entry", "request_options": {"return_counts": True}}
    body = get("https://search.rcsb.org/rcsbsearch/v2/query", q)
    return json.loads(body)["total_count"] if body else 0


if __name__ == "__main__":
    known = pd.read_csv("data/structures.tsv", sep="\t")
    rows = []
    cands = candidates()
    print(len(cands), "candidates released from", RELEASED_FROM)
    for pdb in cands:
        if pdb in set(known.pdb):
            continue
        info = entry_info(pdb)
        if any(w in (info["title"] + info["organism"]).lower() for w in ("de novo", "design", "synthetic")):
            continue
        info.pop("sequence")  # entity 1's; the chain actually read gives the sequence
        r = row(pdb, "recent", **info)
        if not r or not 60 <= r["length"] <= 150 or earlier_relatives(r["sequence"]) > 0:
            continue
        # one per 50% cluster: a sequence search of the new one, restricted to the entries kept so far
        q = {"query": {"type": "terminal", "service": "sequence", "parameters": {
            "evalue_cutoff": 1e-3, "identity_cutoff": 0.5, "sequence_type": "protein", "value": r["sequence"]}},
            "return_type": "entry", "request_options": {"paginate": {"start": 0, "rows": 1000}}}
        body = get("https://search.rcsb.org/rcsbsearch/v2/query", q)
        hits = {h["identifier"] for h in json.loads(body)["result_set"]} if body else set()
        if hits & ({x["pdb"] for x in rows} | set(known[known.tier == "recent"].pdb)):
            continue
        rows.append(r)
        print(pdb, r["released"], r["length"], flush=True)
    out = pd.DataFrame(rows)
    out.to_csv("data/recent_more.tsv", sep="\t", index=False)
    print(len(out), "more new proteins")
