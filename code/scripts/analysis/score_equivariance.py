"""Score the equivariance run -> results/equivariance/scored.tsv and a printed summary. Free.

Per structure and condition, the K predictions of residue k+1 (N, CA, C), mapped back to the
deposited frame for the rotated runs, are compared pairwise:
- spread_ca: median pairwise C-alpha distance (A); spread_psi: median pairwise difference in psi(k)
  (degrees), psi built from the true residue k and the predicted N of k+1.
Conditions: orig (the same file K times: eps_0), text (serials and B-factors changed: eps_text),
rot (K random rigid motions: eps_eq). Also cross_ca / cross_psi: rotated predictions against the
orig ones (distance from f(x)), acc_psi / acc_ca: error against the truth (eps_acc), and mean_psi:
the error of the K predictions averaged (what is left once run-to-run noise averages out).

    uv run python scripts/analysis/score_equivariance.py
"""

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from structure_probe import formats, probe
from structure_probe.structure import dihedral

sys.path.insert(0, "scripts/probe")
from run_equivariance import PER_TIER, cut, motion  # noqa: E402


def angdiff(a, b):
    return abs((a - b + 180) % 360 - 180)


if __name__ == "__main__":
    chains = {s.pdb: probe.chain_of(s) for s in probe.chosen(PER_TIER)}
    rows = []
    for p in sorted(Path("results/equivariance").glob("*.jsonl")):
        preds = {}
        for r in map(json.loads, p.open()):
            if "error" in r:
                continue
            ch, k = chains[r["pdb"]], r["k"]
            try:
                got = formats.parse(r["text"], "pdb", ch.xyz, k)
            except Exception:
                got = np.zeros((0, 3, 3))
            if not len(got):
                preds.setdefault((r["model"], r["pdb"], r["cond"]), [])
                continue
            x = got[0]
            if r["cond"] == "rot":
                R, t = motion(r["pdb"], r["rep"])
                x = (x - t) @ R + ch.xyz[:, 1].mean(0)
            preds.setdefault((r["model"], r["pdb"], r["cond"]), []).append(x)
        for (model, pdb, cond), xs in preds.items():
            ch = chains[pdb]
            k = cut(ch, pdb)
            n0, ca0, c0 = ch.xyz[k - 1, :3]
            true_psi = dihedral(n0, ca0, c0, ch.xyz[k, 0])
            psi = [dihedral(n0, ca0, c0, x[0]) for x in xs]
            pairs = list(itertools.combinations(range(len(xs)), 2))
            row = {"model": model, "pdb": pdb, "tier": next(s.tier for s in probe.chosen(PER_TIER) if s.pdb == pdb),
                   "cond": cond, "n": len(xs),
                   "spread_ca": float(np.median([np.linalg.norm(xs[i][1] - xs[j][1]) for i, j in pairs])) if pairs else np.nan,
                   "spread_psi": float(np.median([angdiff(psi[i], psi[j]) for i, j in pairs])) if pairs else np.nan,
                   "acc_psi": float(np.median([angdiff(a, true_psi) for a in psi])) if psi else np.nan,
                   "acc_ca": float(np.median([np.linalg.norm(x[1] - ch.xyz[k, 1]) for x in xs])) if xs else np.nan,
                   "mean_psi": angdiff(dihedral(n0, ca0, c0, np.mean([x[0] for x in xs], 0)), true_psi) if xs else np.nan}
            orig = preds.get((model, pdb, "orig"), [])
            if cond != "orig" and orig and xs:
                opsi = [dihedral(n0, ca0, c0, x[0]) for x in orig]
                row["cross_ca"] = float(np.median([np.linalg.norm(a[1] - b[1]) for a in xs for b in orig]))
                row["cross_psi"] = float(np.median([angdiff(a, b) for a in psi for b in opsi]))
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv("results/equivariance/scored.tsv", sep="\t", index=False)
    pd.set_option("display.width", 200)
    print(df.groupby(["model", "cond"])[["n", "spread_ca", "spread_psi", "cross_ca", "cross_psi", "acc_ca", "acc_psi", "mean_psi"]].median().round(2).to_string())
