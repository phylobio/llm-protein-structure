"""Data for blog/figs/task_next.html: what experiment A asks (next residue), on the case of the rotation figure. Free.

PDB 27JK cut after residue 115, rotated and moved (the main condition, results/a), Fable 5.2's reply.
- The prompt is rebuilt with structure_probe.probe.cases_a exactly as scripts/probe/run.py builds it
  (results/a stores replies, not prompts); the cut must be one of the three cases_a draws for 27JK.
- The reply is Fable's in results/a/claude-fable-5-2.jsonl (data, never executed), checked against the
  lines shown in blog/figs/rotation.html.
- Scores from results/a/scored.tsv (scripts/analysis/score.py): psi error of residue 115 for Fable and
  for the closest-fragment baseline (knn_psi_err).
- Lines are trimmed to atom, residue, number and x y z (task_common.trim); the C-alpha error is checked.

    uv run python blog/build/task_next.py
"""

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from task_common import write  # noqa: E402

from structure_probe import baseline, probe  # noqa: E402
from structure_probe.structure import dihedral, internal  # noqa: E402

MODEL, NAME, PDB, K = "claude-fable-5-2", "Fable 5.2", "27JK", 115

case = next(c for c in probe.cases_a({"famous": 9, "old": 40, "recent": 22}, 3, fmts=("pdb",))
            if c["pdb"] == PDB and c["k"] == K)
prompt = case["prompt"]
instr, context = prompt.split("\n\n", 1)
lines = context.splitlines()
assert lines[-1].split()[2:6] == ["C", "THR", "A", str(K)], lines[-1]

rec = next(r for r in map(json.loads, open(f"results/a/{MODEL}.jsonl"))
           if r["pdb"] == PDB and r["k"] == K and r["fmt"] == "pdb")
reply = [ln.rstrip() for ln in rec["text"].strip().splitlines()]
assert len(reply) == 5
rot = json.loads(re.search(r"/\*DATA\*/(.*?)/\*END\*/", Path("blog/figs/rotation.html").read_text(), re.S).group(1))
assert [ln.rstrip() for ln in rot["frames"]["moved"]["reply"]] == reply

sc = pd.read_csv("results/a/scored.tsv", sep="\t")
row = sc[(sc.model == MODEL) & (sc.pdb == PDB) & (sc.k == K) & (sc.fmt == "pdb") & (sc.frame == "moved")].iloc[0]
err, knn = round(float(row.psi_err), 1), round(float(row.knn_psi_err), 1)
assert (err, knn) == (rot["frames"]["moved"]["psi_err"], rot["frames"]["moved"]["knn_psi_err"])

# coordinates: the rotated chain the model saw, and the reply's atoms
s = probe.structures().set_index("pdb").loc[PDB].copy()
s["pdb"] = PDB
ch = probe.posed(probe.chain_of(s), probe.pose_seed(PDB))
xyz = ch.xyz  # (L, 4, 3) N CA C O, residue i+1 at row i
got = {}
for ln in reply:
    got[(int(ln[22:26]), ln[12:16].strip())] = np.array([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])])
true_psi = dihedral(*xyz[K - 1, :3], xyz[K, 0])
pred_psi = dihedral(*xyz[K - 1, :3], got[(K + 1, "N")])
assert abs(abs((pred_psi - true_psi + 180) % 360 - 180) - row.psi_err) < 1e-2

ca_err = float(np.linalg.norm(got[(K + 1, "CA")] - xyz[K, 1]))
assert abs(ca_err - row.ca_err) < 1e-6

ang = internal(xyz)
knn_psi = float(baseline.predict(ang[:, [0, 2]], K - 1)[0])
assert abs(abs((knn_psi - true_psi + 180) % 360 - 180) - row.knn_psi_err) < 1e-2
data = {
    "kind": "next",
    "ask": "Continue the structure: write the next amino acid.",
    "steps": [
        {"label": "Given", "sub": f"amino acids 1 to {K} as a PDB file; the last stops before its O"},
        {"label": f"{NAME} writes", "sub": f"amino acid {K + 1}, and the O it was missing"},
        {"label": "Scored", "sub": "ψ, from the coordinates it wrote: where the next amino acid goes"},
    ],
    # dihedral angles as measured (degrees); only the differences are shown as numbers
    "psi": {"true": round(float(true_psi), 1), "fable": round(float(pred_psi), 1), "knn": round(knn_psi, 1)},
    "err": f"{err:.0f}°", "knnErr": f"{knn:.0f}°", "model": NAME,
}
cap = f"Human ASPRV1 (PDB {PDB}), released after every model's cutoff, rotated at random; one of three random cuts."
write("task_next", "fable", data, cap)
print(json.dumps({"lines": len(lines), "psi_err": err, "knn_psi_err": knn, "ca_err": round(ca_err, 3), "knn_psi": round(knn_psi, 1),
                  "true_psi": round(float(true_psi), 1), "pred_psi": round(float(pred_psi), 1)}, indent=1))
