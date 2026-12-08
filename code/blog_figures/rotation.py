"""Data for blog/figs/rotation.html: rotate the protein, and Fable 5.2's next residue rotates with it. Free.

PDB 27JK cut after residue 115, as filed (results/a_orig) and rotated at random (results/a, the rigid move of
structure_probe.probe.mover). Ported from the two-panel figure on the author's blog: both panels draw the
as-filed chain; the rotated panel rotates its camera by the same move, so it shows the rotated file as it is, and
Fable's answer to the rotated file is drawn after mapping it back by the inverse move.
- Replies are Fable's in results/a_orig and results/a (data, never executed).
- The chain is rebuilt as scripts/analysis/score.py builds it (probe.chain_of, probe.posed); the file end is
  formats.write, as in the prompt; the reply in each frame is checked against scored.tsv (psi, C-alpha error).
- Psi errors, the nearest-fragment baseline (knn_psi_err) and the medians from results/a*/scored.tsv; the
  medians over the cuts (3 per protein) of the 71 proteins scored in both frames.

    uv run python blog/build/rotation.py
"""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from structure_probe import formats, probe
from structure_probe.structure import dihedral, random_pose

FRAG = Path("blog/figs/rotation.html")
MODEL, PDB, K = "claude-fable-5-2", "27JK", 115
ATOMS = ["N", "CA", "C"]

s = probe.structures().set_index("pdb").loc[PDB].copy()
s["pdb"] = PDB
chains = {"orig": probe.chain_of(s)}
chains["moved"] = probe.posed(chains["orig"], probe.pose_seed(PDB))
move = probe.mover(chains["orig"], probe.pose_seed(PDB))
R, t = random_pose(probe.pose_seed(PDB))
centre = chains["orig"].xyz[:, 1].mean(0)
back = lambda x: (np.asarray(x) - t) @ R + centre  # noqa: E731  the inverse of move
assert np.allclose(move(chains["orig"].xyz[K - 1]), chains["moved"].xyz[K - 1])
assert np.allclose(back(chains["moved"].xyz[K - 1]), chains["orig"].xyz[K - 1])
angle = float(np.degrees(np.arccos((np.trace(R) - 1) / 2)))
axis = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
axis /= np.linalg.norm(axis)  # rotating by angle about axis is R


def atoms(lines):
    return {(int(ln[22:26]), ln[12:16].strip()): np.array([float(ln[c:c + 8]) for c in (30, 38, 46)]) for ln in lines}


F = {}
for frame, path in (("orig", "results/a_orig"), ("moved", "results/a")):
    rec = next(r for r in map(json.loads, open(f"{path}/{MODEL}.jsonl"))
               if r["pdb"] == PDB and r["k"] == K and r["fmt"] == "pdb")
    reply = [ln.rstrip() for ln in rec["text"].strip().splitlines()]
    got = atoms(reply)
    xyz = chains[frame].xyz  # (L, 4, 3) N CA C O; residue i+1 at row i
    d = pd.read_csv(f"{path}/scored.tsv", sep="\t")
    d = d[(d.model == MODEL) & (d.fmt == "pdb") & (d.frame == frame)]
    row = d[(d.pdb == PDB) & (d.k == K)].iloc[0]
    psi = dihedral(*xyz[K - 1, :3], got[(K + 1, "N")]) - dihedral(*xyz[K - 1, :3], xyz[K, 0])
    assert abs(abs((psi + 180) % 360 - 180) - row.psi_err) < 1e-2, frame
    assert abs(np.linalg.norm(got[(K + 1, "CA")] - xyz[K, 1]) - row.ca_err) < 1e-6, frame
    pred = np.stack([got[(K + 1, a)] for a in ATOMS])
    F[frame] = {"context_tail": formats.write(chains[frame], K, "pdb").splitlines()[-3:], "reply": reply,
                "pred_next": np.round(pred if frame == "orig" else back(pred), 3).tolist(),
                "psi_err": round(float(row.psi_err), 1), "knn_psi_err": round(float(row.knn_psi_err), 1),
                "cuts": d[["pdb", "k", "psi_err"]]}

# medians over the same cuts in both frames (results/a has more new proteins than results/a_orig)
both = F["orig"]["cuts"].merge(F["moved"]["cuts"], on=["pdb", "k"], suffixes=("_orig", "_moved"))
assert len(both) == len(F["orig"]["cuts"])
for frame in F:
    del F[frame]["cuts"]
    F[frame]["median"] = round(float(both[f"psi_err_{frame}"].median()), 1)
    F[frame]["n_prot"] = int(both.pdb.nunique())

orig = chains["orig"]
apart = float(np.linalg.norm(np.array(F["orig"]["pred_next"][1]) - np.array(F["moved"]["pred_next"][1])))
pdb_text = "\n".join(ln[:66] for ln in formats.write(orig, K, "pdb").splitlines())
D = {"pdb": PDB, "k": K, "frames": F, "pdb_text": pdb_text, "true_next": np.round(orig.xyz[K, :3], 3).tolist(),
     "axis": np.round(axis, 5).tolist(), "angle_deg": round(angle, 2), "apart": round(apart, 3)}

html = FRAG.read_text()
blob = json.dumps(D, separators=(",", ":"))
html = re.sub(r"/\*DATA\*/.*?/\*END\*/", lambda _: f"/*DATA*/{blob}/*END*/", html, count=1, flags=re.S)
FRAG.write_text(html)
print(json.dumps({"angle_deg": D["angle_deg"], "axis": D["axis"], "apart_A": D["apart"],
                  **{f"{f}_{k}": F[f][k] for f in F for k in ("psi_err", "knn_psi_err", "median", "n_prot")}}, indent=1))
