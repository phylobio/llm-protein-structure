"""RCSB access with a disk cache: search, entry data and file downloads."""

import hashlib
import json
import urllib.request
from pathlib import Path

from structure_probe.structure import read

FILES = Path("data/cache/files")
API = Path("data/cache/api")


def get(url: str, data: dict | None = None) -> bytes:
    key = hashlib.sha1((url + json.dumps(data, sort_keys=True)).encode()).hexdigest()
    path = API / key
    if path.exists():
        return path.read_bytes()
    req = urllib.request.Request(url, json.dumps(data).encode() if data else None,
                                 {"Content-Type": "application/json"} if data else {})
    with urllib.request.urlopen(req, timeout=120) as r:
        body = r.read() if r.status == 200 else b""
    API.mkdir(parents=True, exist_ok=True)
    path.write_bytes(body)
    return body


def download(pdb: str) -> bool:
    """The entry's mmCIF and PDB-format files into FILES; False if either is missing."""
    FILES.mkdir(parents=True, exist_ok=True)
    for ext in ("cif", "pdb"):
        path = FILES / f"{pdb}.{ext}"
        if path.exists():
            continue
        try:
            with urllib.request.urlopen(f"https://files.rcsb.org/download/{pdb}.{ext}", timeout=120) as r:
                path.write_bytes(r.read())
        except Exception:
            return False
    return True


def terminal(attribute: str, operator: str, value) -> dict:
    return {"type": "terminal", "service": "text", "parameters": {"attribute": attribute, "operator": operator, "value": value}}


def old_candidates() -> list[str]:
    q = {"query": {"type": "group", "logical_operator": "and", "nodes": [
        terminal("rcsb_accession_info.initial_release_date", "range", {"from": "2018-01-01", "to": "2021-12-31"}),
        terminal("exptl.method", "exact_match", "X-RAY DIFFRACTION"),
        terminal("rcsb_entry_info.resolution_combined", "less_or_equal", 2.0),
        terminal("rcsb_entry_info.polymer_entity_count", "equals", 1),
        terminal("rcsb_entry_info.polymer_entity_count_protein", "equals", 1),
        terminal("entity_poly.rcsb_sample_sequence_length", "range", {"from": 60, "to": 160}),
        terminal("rcsb_entry_info.nonpolymer_entity_count", "equals", 0),
    ]}, "return_type": "entry", "request_options": {"paginate": {"start": 0, "rows": 10000}}}
    hits = json.loads(get("https://search.rcsb.org/rcsbsearch/v2/query", q))["result_set"]
    return sorted(h["identifier"] for h in hits)


def entry_info(pdb: str) -> dict:
    e = json.loads(get(f"https://data.rcsb.org/rest/v1/core/entry/{pdb}"))
    p = json.loads(get(f"https://data.rcsb.org/rest/v1/core/polymer_entity/{pdb}/1"))
    org = [o.get("ncbi_scientific_name", "") for o in p.get("rcsb_entity_source_organism", [])]
    return {"released": e["rcsb_accession_info"]["initial_release_date"][:10], "title": e["struct"]["title"],
            "organism": "; ".join(org), "sequence": p["entity_poly"]["pdbx_seq_one_letter_code_can"]}


def relatives(seq: str, identity: float) -> int:
    """PDB entries holding a chain at >= identity to seq (the entry itself included)."""
    q = {"query": {"type": "terminal", "service": "sequence", "parameters": {
        "evalue_cutoff": 1e-3, "identity_cutoff": identity, "sequence_type": "protein", "value": seq}},
        "return_type": "entry", "request_options": {"return_counts": True}}
    body = get("https://search.rcsb.org/rcsbsearch/v2/query", q)
    return json.loads(body)["total_count"] if body else 0


def row(pdb: str, tier: str, **extra) -> dict | None:
    if not download(pdb):
        return None
    try:
        ch = read(str(FILES / f"{pdb}.cif"), pdb)
    except StopIteration:
        return None
    return {"pdb": pdb, "tier": tier, "chain": ch.chain, "start": ch.auth[0], "end": ch.auth[-1], "length": len(ch),
            "sequence": ch.seq, **extra}
