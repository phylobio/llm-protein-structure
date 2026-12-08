"""ESMFold on experiment C's structures, as a reference for "given the sequence" -> results/c/esmfold.tsv. Free.

Each modelled sequence is folded with the public ESM Atlas API (cached in data/cache/esmfold/).
Scores are those of score_c.py for residues K_C+1.., except that lDDT uses ESMFold's own
coordinates for every residue (its frame differs from the truth's, and lDDT needs no
superposition); ESMFold is not given the first 20 residues' coordinates.

    uv run python scripts/analysis/esmfold_ref.py
    uv run python scripts/analysis/esmfold_ref.py --new
"""

import hashlib
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from structure_probe import rollout

sys.path.insert(0, "scripts/probe")
sys.path.insert(0, "scripts/analysis")
from run_c import chains, chains_new  # noqa: E402
from score_c import BINS  # noqa: E402

CACHE = Path("data/cache/esmfold")


def fold(seq: str) -> str:
    path = CACHE / f"{hashlib.sha1(seq.encode()).hexdigest()[:16]}.pdb"
    if path.exists():
        return path.read_text()
    CACHE.mkdir(parents=True, exist_ok=True)
    for attempt in range(5):
        try:
            req = urllib.request.Request("https://api.esmatlas.com/foldSequence/v1/pdb/", data=seq.encode(), method="POST")
            with urllib.request.urlopen(req, timeout=300) as r:
                text = r.read().decode()
            path.write_text(text)
            return text
        except Exception:
            time.sleep(10 * (attempt + 1))
    raise RuntimeError("ESM Atlas did not answer")


def ca(pdb_text: str) -> np.ndarray:
    return np.array([[float(ln[30:38]), float(ln[38:46]), float(ln[46:54])] for ln in pdb_text.splitlines()
                     if ln.startswith("ATOM") and ln[12:16].strip() == "CA"])


new = "--new" in sys.argv  # the 41 new proteins of experiment C's second run -> results/c_new/esmfold.tsv
out_dir = Path("results/c_new" if new else "results/c")
rows = []
k = rollout.K_C
for cid, tier, ch in (chains_new() if new else chains()):
    pred = ca(fold(ch.seq))
    assert len(pred) == len(ch), (cid, len(pred), len(ch))
    true = ch.xyz[:, 1]
    err_pred = rollout.kabsch(pred, true)  # superposed on the truth, for the per-distance errors
    err = np.linalg.norm(err_pred[k:] - true[k:], axis=1)
    row = {"model": "ESMFold", "pdb": cid, "tier": tier, "seq": True, "lddt": rollout.lddt_ca(pred, true, k),
           "tm": rollout.tm_score(pred[k:], true[k:]), "rmsd": rollout.rmsd_ca(pred[k:], true[k:])}
    for lo, hi in BINS:
        row[f"err_{lo}_{hi}"] = float(np.median(err[lo - 1:hi])) if len(err[lo - 1:hi]) else np.nan
    rows.append(row)
    print(cid, round(row["lddt"], 2), round(row["tm"], 2), flush=True)
df = pd.DataFrame(rows)
out_dir.mkdir(parents=True, exist_ok=True)
df.to_csv(out_dir / "esmfold.tsv", sep="\t", index=False)
print(df[["lddt", "tm"]].median().round(2))
