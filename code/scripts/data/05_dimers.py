"""Dimers released after the models' cutoff, for the docking experiment -> data/dimers.tsv. Free.

RCSB entries released from 2026-08-01: X-ray at 2.8 A or better, exactly two protein chains in the
deposited model, either two different entities (hetero) or two copies of one (homo), each chain 50-250
residues with backbone atoms. Kept if the two chains make an interface of at least 10 C-alpha pairs
within 8 A. For each chain: whether an entry released before 2026-07-01 holds a chain at 50%
identity or more (a relative the models may have seen).

    uv run python scripts/data/05_dimers.py
"""

import json

import gemmi
import numpy as np
import pandas as pd

from structure_probe.rcsb import FILES, download, get, terminal
from structure_probe.structure import THREE

CUTOFF, RELEASED_FROM = "2026-07-01", "2026-08-01"


def candidates(kind: str) -> list[str]:
    n_entities = 2 if kind == "hetero" else 1
    q = {"query": {"type": "group", "logical_operator": "and", "nodes": [
        terminal("rcsb_accession_info.initial_release_date", "greater_or_equal", RELEASED_FROM),
        terminal("exptl.method", "exact_match", "X-RAY DIFFRACTION"),
        terminal("rcsb_entry_info.resolution_combined", "less_or_equal", 2.8),
        terminal("rcsb_entry_info.polymer_entity_count_protein", "equals", n_entities),
        terminal("rcsb_entry_info.polymer_entity_count", "equals", n_entities),
        terminal("rcsb_entry_info.deposited_polymer_entity_instance_count", "equals", 2)]},
        "return_type": "entry", "request_options": {"paginate": {"start": 0, "rows": 10000}}}
    body = get("https://search.rcsb.org/rcsbsearch/v2/query", q)
    return sorted(h["identifier"] for h in json.loads(body)["result_set"]) if body else []


def chains(pdb: str) -> list[tuple[str, str, np.ndarray]]:
    """(chain name, sequence, (L, 4, 3) backbone) of each protein chain, residues with N, CA, C, O."""
    st = gemmi.read_structure(str(FILES / f"{pdb}.cif"))
    out = []
    for ch in st[0]:
        res = [r for r in ch.get_polymer() if r.name in THREE and all(r.find_atom(a, "*") for a in ("N", "CA", "C", "O"))]
        if res:
            out.append((ch.name, "".join(THREE[r.name] for r in res),
                        np.array([[r.find_atom(a, "*").pos.tolist() for a in ("N", "CA", "C", "O")] for r in res])))
    return out


def earlier_relatives(seq: str) -> int:
    q = {"query": {"type": "group", "logical_operator": "and", "nodes": [
        {"type": "terminal", "service": "sequence", "parameters": {
            "evalue_cutoff": 1e-3, "identity_cutoff": 0.5, "sequence_type": "protein", "value": seq}},
        terminal("rcsb_accession_info.initial_release_date", "less", CUTOFF)]},
        "return_type": "entry", "request_options": {"return_counts": True}}
    body = get("https://search.rcsb.org/rcsbsearch/v2/query", q)
    return json.loads(body)["total_count"] if body else 0


if __name__ == "__main__":
    rows = []
    for kind in ("hetero", "homo"):
        cands = candidates(kind)
        print(kind, len(cands), "candidates", flush=True)
        for pdb in cands:
            if not download(pdb):
                continue
            try:
                cs = chains(pdb)
            except Exception:
                continue
            if len(cs) != 2 or not all(50 <= len(c[1]) <= 250 for c in cs):
                continue
            ca_a, ca_b = cs[0][2][:, 1], cs[1][2][:, 1]
            n_contacts = int((np.linalg.norm(ca_a[:, None] - ca_b[None], axis=-1) < 8).sum())
            if n_contacts < 10:
                continue
            rel = [earlier_relatives(c[1]) for c in cs]
            rows.append({"pdb": pdb, "kind": kind, "chain_a": cs[0][0], "chain_b": cs[1][0], "len_a": len(cs[0][1]),
                         "len_b": len(cs[1][1]), "contacts": n_contacts, "relatives_a": rel[0], "relatives_b": rel[1],
                         "seq_a": cs[0][1], "seq_b": cs[1][1]})
            print(pdb, kind, len(cs[0][1]), len(cs[1][1]), n_contacts, rel, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv("data/dimers.tsv", sep="\t", index=False)
    print(df.groupby("kind").size().to_dict(), "| no earlier relative for either chain:",
          int(((df.relatives_a == 0) & (df.relatives_b == 0)).sum()))
