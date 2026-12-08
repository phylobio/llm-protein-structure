"""Score experiment C -> results/<dir>/scored.tsv and a printed summary. Free.

Per structure and condition: residues written, C-alpha lDDT of the predicted part (against every
residue within 15 A, the given part included; unwritten residues score 0), TM-score of the
predicted part, C-alpha RMSD of the residues written after the best superposition, and the C-alpha error (no superposition, in the frame the model saw) at 1-5,
6-15, 16-30 and 31+ residues past the cut. Baselines on the same structures, from the same 20
given residues: an ideal alpha helix, and the nearest-neighbour baseline of experiment A rolled
forward residue by residue (it knows how backbones bend in general, nothing of the protein).

    uv run python scripts/analysis/score_c.py results/c
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from structure_probe import baseline, rollout
from structure_probe.structure import extend, internal

sys.path.insert(0, "scripts/probe")
from run_c import chains, chains_new  # noqa: E402

BINS = [(1, 5), (6, 15), (16, 30), (31, 999)]
IDEAL = {"CA-C-N": 117.2, "C-N-CA": 121.7, "N-CA-C": 111.2}


def helix(xyz: np.ndarray, k: int, n: int) -> np.ndarray:
    rows = [(-47.0, 180.0, IDEAL["CA-C-N"], IDEAL["C-N-CA"], -57.0, IDEAL["N-CA-C"])] * n
    return extend(xyz[:k, :3], rows)


def knn_rollout(xyz: np.ndarray, k: int, n: int) -> np.ndarray:
    ang = internal(xyz[:k + 1])  # the angles the given residues fix (psi of residue k is predicted)
    phi_psi = np.full((k + n, 2), np.nan)
    phi_psi[:k] = ang[:k][:, [0, 2]]
    phi_psi[k - 1, 1] = np.nan
    rows = []
    for j in range(k - 1, k + n - 1):
        psi, phi_next = baseline.predict(phi_psi, j)
        phi_psi[j, 1], phi_psi[j + 1, 0] = psi, phi_next
        rows.append((psi, 180.0, IDEAL["CA-C-N"], IDEAL["C-N-CA"], phi_next, IDEAL["N-CA-C"]))
    return extend(xyz[:k, :3], rows)


def scores(pred_ca: np.ndarray, true_ca: np.ndarray, k: int) -> dict:
    """pred_ca: (L - k, 3) for the predicted part, NaN where unwritten."""
    whole = np.concatenate([true_ca[:k], pred_ca])
    err = np.linalg.norm(pred_ca - true_ca[k:], axis=1)
    out = {"lddt": rollout.lddt_ca(whole, true_ca, k), "tm": rollout.tm_score(pred_ca, true_ca[k:]),
           "rmsd": rollout.rmsd_ca(pred_ca, true_ca[k:])}
    for lo, hi in BINS:
        e = err[lo - 1:hi]
        out[f"err_{lo}_{hi}"] = float(np.nanmedian(e)) if len(e) and not np.isnan(e).all() else np.nan
    return out


if __name__ == "__main__":
    d = Path(sys.argv[1])
    # the truth in the frame the model saw
    truth = {cid: ch for cid, _, ch in (chains_new() if d.name == "c_new" else chains(orig=d.name == "c_orig"))}
    k = rollout.K_C
    rows = []
    for cid, ch in truth.items():
        n = len(ch) - k
        for name, pred in (("ideal helix", helix(ch.xyz, k, n)), ("similar segments", knn_rollout(ch.xyz, k, n))):
            rows.append({"model": name, "pdb": cid, "seq": None, **scores(pred[:, 1], ch.xyz[:, 1], k)})
    for p in sorted(d.glob("*.jsonl")):
        for r in map(json.loads, p.open()):
            ch = truth[r["pdb"]]
            n = len(ch) - k
            pred = np.full((n, 3), np.nan)
            got = np.array(r["pred"]).reshape(-1, 3, 3)[:n]
            pred[: len(got)] = got[:, 1]
            calls = r["calls"]
            rows.append({"model": r["model"], "pdb": r["pdb"], "tier": r["tier"], "seq": r["seq"], "written": r["written"],
                         "to_write": n, "calls": len(calls), "errors": sum("error" in c for c in calls),
                         "out_tokens": sum((c.get("usage") or {}).get("output_tokens") or (c.get("usage") or {}).get("completion_tokens") or 0 for c in calls),
                         **scores(pred, ch.xyz[:, 1], k)})
    df = pd.DataFrame(rows)
    df.to_csv(d / "scored.tsv", sep="\t", index=False)
    pd.set_option("display.width", 200)
    cols = ["lddt", "tm", "rmsd"] + [f"err_{lo}_{hi}" for lo, hi in BINS]
    print(df.groupby(["model", "seq"], dropna=False)[cols].median().round(2).to_string())
