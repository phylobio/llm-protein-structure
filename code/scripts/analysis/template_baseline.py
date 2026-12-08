"""A known-template baseline for experiment C -> results/c_new/template.tsv and results/c/template.tsv. Free.

For each protein: the best-scoring PDB entry released before 2026-07-01 that RCSB's sequence
search finds (e-value < 0.1, any identity; the protein's own entry excluded); the query aligned to
the template's chain (global alignment, BLOSUM62, gap -10/-1); the template superposed on the first
20 given residues by their aligned pairs (at least 3); the rest of the chain = the aligned
template C-alphas (unaligned residues are missing and score 0). Scored as in score_c.py.

    uv run python scripts/analysis/template_baseline.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from structure_probe import layer2, rollout
from structure_probe.rcsb import FILES, download, get, terminal

sys.path.insert(0, "scripts/probe")
from run_c import chains, chains_new  # noqa: E402

CUTOFF = "2026-07-01"
B62_TEXT = """A R N D C Q E G H I L K M F P S T W Y V
A 4 -1 -2 -2 0 -1 -1 0 -2 -1 -1 -1 -1 -2 -1 1 0 -3 -2 0
R -1 5 0 -2 -3 1 0 -2 0 -3 -2 2 -1 -3 -2 -1 -1 -3 -2 -3
N -2 0 6 1 -3 0 0 0 1 -3 -3 0 -2 -3 -2 1 0 -4 -2 -3
D -2 -2 1 6 -3 0 2 -1 -1 -3 -4 -1 -3 -3 -1 0 -1 -4 -3 -3
C 0 -3 -3 -3 9 -3 -4 -3 -3 -1 -1 -3 -1 -2 -3 -1 -1 -2 -2 -1
Q -1 1 0 0 -3 5 2 -2 0 -3 -2 1 0 -3 -1 0 -1 -2 -1 -2
E -1 0 0 2 -4 2 5 -2 0 -3 -3 1 -2 -3 -1 0 -1 -3 -2 -2
G 0 -2 0 -1 -3 -2 -2 6 -2 -4 -4 -2 -3 -3 -2 0 -2 -2 -3 -3
H -2 0 1 -1 -3 0 0 -2 8 -3 -3 -1 -2 -1 -2 -1 -2 -2 2 -3
I -1 -3 -3 -3 -1 -3 -3 -4 -3 4 2 -3 1 0 -3 -2 -1 -3 -1 3
L -1 -2 -3 -4 -1 -2 -3 -4 -3 2 4 -2 2 0 -3 -2 -1 -2 -1 1
K -1 2 0 -1 -3 1 1 -2 -1 -3 -2 5 -1 -3 -1 0 -1 -3 -2 -2
M -1 -1 -2 -3 -1 0 -2 -3 -2 1 2 -1 5 0 -2 -1 -1 -1 -1 1
F -2 -3 -3 -3 -2 -3 -3 -3 -1 0 0 -3 0 6 -4 -2 -2 1 3 -1
P -1 -2 -2 -1 -3 -1 -1 -2 -2 -3 -3 -1 -2 -4 7 -1 -1 -4 -3 -2
S 1 -1 1 0 -1 0 0 0 -1 -2 -2 0 -1 -2 -1 4 1 -3 -2 -2
T 0 -1 0 -1 -1 -1 -1 -2 -2 -1 -1 -1 -1 -2 -1 1 5 -2 -2 0
W -3 -3 -4 -4 -2 -2 -3 -2 -2 -3 -2 -3 -1 1 -4 -3 -2 11 2 -3
Y -2 -2 -2 -3 -2 -1 -2 -3 2 -1 -1 -2 -1 3 -3 -2 -2 2 7 -1
V 0 -3 -3 -3 -1 -2 -2 -3 -3 3 1 -2 1 -1 -2 -2 0 -3 -1 4"""
_rows = [r.split() for r in B62_TEXT.splitlines()]
AA = _rows[0]
B62 = {(a, AA[j]): int(v) for r in _rows[1:] for a, *vals in [r] for j, v in enumerate(vals)}


def align(q: str, t: str, go: int = -10, ge: int = -1) -> list[tuple[int, int]]:
    """Global alignment (Gotoh, affine gaps) -> aligned index pairs (query, template)."""
    n, m, NEG = len(q), len(t), -10**9
    M = np.full((n + 1, m + 1), NEG, float)
    X = np.full((n + 1, m + 1), NEG, float)  # gap in template
    Y = np.full((n + 1, m + 1), NEG, float)  # gap in query
    M[0, 0] = 0
    for i in range(1, n + 1):
        X[i, 0] = go + (i - 1) * ge
    for j in range(1, m + 1):
        Y[0, j] = go + (j - 1) * ge
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            s = B62.get((q[i - 1], t[j - 1]), -1)
            M[i, j] = s + max(M[i - 1, j - 1], X[i - 1, j - 1], Y[i - 1, j - 1])
            X[i, j] = max(M[i - 1, j] + go, X[i - 1, j] + ge)
            Y[i, j] = max(M[i, j - 1] + go, Y[i, j - 1] + ge)
    i, j, state = n, m, int(np.argmax([M[n, m], X[n, m], Y[n, m]]))
    pairs = []
    while i > 0 and j > 0:
        if state == 0:
            pairs.append((i - 1, j - 1))
            s = B62.get((q[i - 1], t[j - 1]), -1)
            prev = [M[i - 1, j - 1], X[i - 1, j - 1], Y[i - 1, j - 1]]
            state = int(np.argmax([abs(p + s - M[i, j]) < 1e-6 and p > NEG / 2 for p in prev]))
            i, j = i - 1, j - 1
        elif state == 1:
            state = 0 if abs(M[i - 1, j] + go - X[i, j]) < 1e-6 else 1
            i -= 1
        else:
            state = 0 if abs(M[i, j - 1] + go - Y[i, j]) < 1e-6 else 2
            j -= 1
    return pairs[::-1]


def best_template(seq: str, self_pdb: str) -> list[tuple[str, float]]:
    q = {"query": {"type": "group", "logical_operator": "and", "nodes": [
        {"type": "terminal", "service": "sequence", "parameters": {
            "evalue_cutoff": 0.1, "identity_cutoff": 0, "sequence_type": "protein", "value": seq}},
        terminal("rcsb_accession_info.initial_release_date", "less", CUTOFF)]},
        "return_type": "polymer_entity", "request_options": {"paginate": {"start": 0, "rows": 10}, "scoring_strategy": "sequence"}}
    body = get("https://search.rcsb.org/rcsbsearch/v2/query", q)
    hits = json.loads(body)["result_set"] if body else []
    return [(h["identifier"], h["score"]) for h in hits if not h["identifier"].startswith(self_pdb)]


def predict(ch, k: int = rollout.K_C) -> tuple[np.ndarray, dict]:
    L, true = len(ch), ch.xyz[:, 1]
    for ent, score in best_template(ch.seq, ch.pdb):
        entry = ent.split("_")[0]
        if not download(entry):
            continue
        try:
            res = layer2.residues(str(FILES / f"{entry}.cif"), ent)
        except Exception:
            continue
        nums = sorted(res)
        tseq = "".join({"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H",
                        "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
                        "TYR": "Y", "VAL": "V"}[res[n][0]] for n in nums)
        pairs = align(ch.seq, tseq)
        tca = np.array([res[n][1][1] for n in nums])
        seed = [(i, j) for i, j in pairs if i < k]
        if len(seed) < 3:
            continue
        P, Q = tca[[j for _, j in seed]], true[[i for i, _ in seed]]
        pc, qc = P.mean(0), Q.mean(0)
        U, _, Vt = np.linalg.svd((P - pc).T @ (Q - qc))
        d = np.sign(np.linalg.det(U @ Vt))
        R = (U @ np.diag([1, 1, d]) @ Vt).T
        pred = np.full((L, 3), np.nan)
        pred[:k] = true[:k]
        for i, j in pairs:
            if i >= k:
                pred[i] = R @ (tca[j] - pc) + qc
        ident = np.mean([ch.seq[i] == tseq[j] for i, j in pairs])
        return pred, {"template": ent, "identity": round(float(ident), 3), "aligned": len(pairs), "seed_pairs": len(seed)}
    return np.full((L, 3), np.nan), {"template": None}


if __name__ == "__main__":
    for name, items in (("c", chains()), ("c_new", chains_new())):
        rows = []
        for cid, tier, ch in items:
            pred, info = predict(ch)
            k = rollout.K_C
            rows.append({"model": "template", "pdb": cid, "tier": tier, **info,
                         "lddt": rollout.lddt_ca(pred, ch.xyz[:, 1], k), "tm": rollout.tm_score(pred[k:], ch.xyz[k:, 1]),
                         "rmsd": rollout.rmsd_ca(pred[k:], ch.xyz[k:, 1])})
            print(name, cid, tier, info.get("template"), info.get("identity"), round(rows[-1]["lddt"], 2), flush=True)
        df = pd.DataFrame(rows)
        Path(f"results/{name}").mkdir(parents=True, exist_ok=True)
        df.to_csv(f"results/{name}/template.tsv", sep="\t", index=False)
        print(name, df.groupby("tier")[["lddt", "tm", "identity"]].median().round(2).to_string())
