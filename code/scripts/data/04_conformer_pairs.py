"""Pairs of conformations of the same sequence, for layer 2 -> data/conformer_pairs.tsv. Free.

1. RCSB groups of protein entities at 100% sequence identity: X-ray at 2.5 A or better, 80-250
   residues; groups of 3-50 entries (larger groups are mostly textbook proteins); a random 1,500.
2. For up to 6 entries per group (spread over the group), the C-alphas of the entity's first
   chain (RCSB ModelServer; cached), keyed by author residue number.
3. Every pair within a group: residues present in both with the same residue type; kept if they
   cover at least 90% of the shorter chain and 80 residues; C-alpha RMSD after superposition.
   The pair with the largest RMSD is the group's candidate if it is 3 A or more.
4. Titles naming textbook proteins are dropped; then one pair per 30% sequence-identity cluster
   (RCSB grouping of the candidates' entities), the one with the largest RMSD.

    uv run python scripts/data/04_conformer_pairs.py
"""

import gzip
import hashlib
import json
import random
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from structure_probe.rcsb import get, terminal

CA_CACHE = Path("data/cache/ca")
MAX_GROUP, MIN_GROUP, PER_GROUP = 50, 3, 6
N_GROUPS = 1500  # a random sample of the groups is enough (about 8% give a pair)
MIN_RMSD, MIN_COVER, MIN_COMMON = 3.0, 0.9, 80
FAMOUS = ("lysozyme", "calmodulin", "adenylate kinase", "maltose", "hemoglobin", "myoglobin", "ubiquitin", "green fluorescent",
          "hiv-1 protease", "trypsin", "thrombin", "insulin", "ribonuclease a", "barnase", "kras", "gtpase hras", "ras ",
          "dihydrofolate reductase", "thioredoxin", "cytochrome c", "streptavidin", "carbonic anhydrase")


def groups() -> list[list[str]]:
    q = {"query": {"type": "group", "logical_operator": "and", "nodes": [
        terminal("exptl.method", "exact_match", "X-RAY DIFFRACTION"),
        terminal("rcsb_entry_info.resolution_combined", "less_or_equal", 2.5),
        terminal("entity_poly.rcsb_entity_polymer_type", "exact_match", "Protein"),
        terminal("entity_poly.rcsb_sample_sequence_length", "range", {"from": 80, "to": 250})]},
        "return_type": "polymer_entity", "request_options": {
            "group_by": {"aggregation_method": "sequence_identity", "similarity_cutoff": 100},
            "group_by_return_type": "groups", "results_content_type": ["experimental"]}}
    out, start = [], 0
    while True:
        q["request_options"]["paginate"] = {"start": start, "rows": 10000}
        body = get("https://search.rcsb.org/rcsbsearch/v2/query", q)
        page = json.loads(body).get("group_set", []) if body else []
        if not page:
            break
        for g in page:
            if MIN_GROUP <= g["count"] <= MAX_GROUP:
                out.append([x["identifier"] for x in g["result_set"]])
        start += 10000
        print(f"{start} groups read, {len(out)} kept", flush=True)
    return out


def ca(entity: str) -> dict[int, tuple[str, np.ndarray]] | None:
    """{author residue number: (residue name, C-alpha xyz)} of the entity's first chain, first model, first altloc."""
    entry, eid = entity.split("_")
    path = CA_CACHE / f"{entity}.cif.gz"
    if not path.exists():
        url = f"https://models.rcsb.org/v1/{entry}/atoms?label_entity_id={eid}&label_atom_id=CA&model_nums=1&encoding=cif"
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                text = r.read()
        except Exception:
            return None
        CA_CACHE.mkdir(parents=True, exist_ok=True)
        path.write_bytes(gzip.compress(text))
    lines = gzip.decompress(path.read_bytes()).decode().splitlines()
    cols = [ln.split(".", 1)[1].strip() for ln in lines if ln.startswith("_atom_site.")]
    if not cols:
        return None
    ix = {c: cols.index(c) for c in ("label_comp_id", "auth_asym_id", "auth_seq_id", "pdbx_PDB_ins_code", "Cartn_x", "Cartn_y",
                                     "Cartn_z", "label_alt_id", "group_PDB")}
    out, chain = {}, None
    for ln in lines:
        t = ln.split()
        if len(t) != len(cols) or t[0] not in ("ATOM", "HETATM"):
            continue
        if chain is None:
            chain = t[ix["auth_asym_id"]]
        if t[ix["auth_asym_id"]] != chain or t[ix["pdbx_PDB_ins_code"]] not in ("?", ".") or t[ix["label_alt_id"]] not in (".", "A"):
            continue
        num = int(t[ix["auth_seq_id"]])
        out.setdefault(num, (t[ix["label_comp_id"]], np.array([float(t[ix[c]]) for c in ("Cartn_x", "Cartn_y", "Cartn_z")])))
    return out


def rmsd(a: dict, b: dict) -> tuple[float, int, float]:
    common = [n for n in a if n in b and a[n][0] == b[n][0]]
    if not common:
        return 0.0, 0, 0.0
    P, Q = np.array([a[n][1] for n in common]), np.array([b[n][1] for n in common])
    P, Q = P - P.mean(0), Q - Q.mean(0)
    U, _, Vt = np.linalg.svd(P.T @ Q)
    d = np.sign(np.linalg.det(U @ Vt))
    R = U @ np.diag([1, 1, d]) @ Vt
    return float(np.sqrt(((P @ R - Q) ** 2).sum(1).mean())), len(common), len(common) / min(len(a), len(b))


def best_pair(members: list[str]) -> dict | None:
    pick = [members[int(i)] for i in np.linspace(0, len(members) - 1, min(PER_GROUP, len(members)))]
    cas = {m: ca(m) for m in pick}
    cas = {m: c for m, c in cas.items() if c}
    best = None
    names = sorted(cas)
    for i, m1 in enumerate(names):
        for m2 in names[i + 1:]:
            if m1.split("_")[0] == m2.split("_")[0]:
                continue
            r, n, cover = rmsd(cas[m1], cas[m2])
            if n >= MIN_COMMON and cover >= MIN_COVER and r >= MIN_RMSD and (best is None or r > best["rmsd"]):
                best = {"a": m1, "b": m2, "rmsd": round(r, 2), "common": n, "group_size": len(members)}
    return best


if __name__ == "__main__":
    gs = groups()
    print(len(gs), "groups of", MIN_GROUP, "to", MAX_GROUP, "entries", flush=True)
    random.Random(0).shuffle(gs)
    gs = gs[:N_GROUPS]
    with ThreadPoolExecutor(8) as pool:
        found = []
        for i, b in enumerate(pool.map(best_pair, gs), 1):
            if b:
                found.append(b)
            if i % 200 == 0:
                print(f"{i}/{len(gs)} groups, {len(found)} pairs", flush=True)
    df = pd.DataFrame(found)
    titles = {}
    for e in df.a:
        entry = json.loads(get(f"https://data.rcsb.org/rest/v1/core/entry/{e.split('_')[0]}"))
        ent = json.loads(get(f"https://data.rcsb.org/rest/v1/core/polymer_entity/{e.replace('_', '/')}"))
        titles[e] = (entry["struct"]["title"], ent["rcsb_polymer_entity"].get("pdbx_description") or "")
    df["title"] = df.a.map(lambda e: titles[e][0])
    df["description"] = df.a.map(lambda e: titles[e][1])
    df = df[~(df.title + " " + df.description).str.lower().str.contains("|".join(FAMOUS), regex=True)]
    # one pair per 30% cluster: RCSB grouping of the candidate entities
    q = {"query": {"type": "terminal", "service": "text", "parameters": {
        "attribute": "rcsb_polymer_entity_container_identifiers.rcsb_id", "operator": "in", "value": list(df.a)}},
        "return_type": "polymer_entity", "request_options": {
            "group_by": {"aggregation_method": "sequence_identity", "similarity_cutoff": 30},
            "group_by_return_type": "groups", "paginate": {"start": 0, "rows": 10000}}}
    cluster = {}
    for g in json.loads(get("https://search.rcsb.org/rcsbsearch/v2/query", q))["group_set"]:
        for x in g["result_set"]:
            cluster[x["identifier"]] = g["identifier"]
    df["cluster30"] = df.a.map(cluster)
    df = df.sort_values("rmsd", ascending=False).drop_duplicates("cluster30")
    df.to_csv("data/conformer_pairs.tsv", sep="\t", index=False)
    print(len(df), "pairs;", df.rmsd.describe().round(2).to_dict())
    sys.exit(0)
