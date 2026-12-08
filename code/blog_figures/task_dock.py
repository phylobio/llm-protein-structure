"""Data for blog/figs/task_dock.html: what the docking test asks, on the dimer of the format figure. Free.

PDB 9TVB (homodimer, chains of 72 and 76 residues), 4 contact pairs given, PDB input, the rigid move (R, t) as
the output (results/dock_pose, fmt pdb_pose), GPT-6.2 Sol's reply.
- Geometry and the prompt rebuilt with scripts/probe/run_dock.py's complexes() and structure_probe.dock, as the
  run built them (results store replies, not prompts); the hints must equal the stored ones.
- The reply is data, never executed: dock._rigid reads its JSON. DockQ recomputed with dock.dockq and checked
  against results/dock_pose/scored.tsv. The other answer form (rewrite chain B's C-alpha lines, fmt pdb) is
  quoted from results/dock with its DockQ.

    uv run python blog/build/task_dock.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, "scripts/probe")
from run_dock import complexes  # noqa: E402
from task_common import write  # noqa: E402

from structure_probe import dock  # noqa: E402

MODEL, NAME, PDB, N = "gpt-6.2-sol", "GPT-6.2 Sol", "9TVB", 4

s, na, a, nb, b, b_true, seed = next(c for c in complexes(False) if c[0].pdb == PDB)
given = dock.hints(a, b_true, 4, seed)[:N]
text = dock.WRITE["pdb"]([("A", na, a), ("B", nb, b)])
prompt = dock.prompt(text, "pdb_pose", 2, given)
instr, body = prompt.split("\n\n", 1)
assert body == text
lines = text.splitlines()

rec = next(r for r in map(json.loads, open(f"results/dock_pose/{MODEL}.jsonl"))
           if r["pdb"] == PDB and r["fmt"] == "pdb_pose" and r.get("hints_n") == N)
assert [tuple(h) for h in rec["hints"]] == [tuple(h) for h in given]
reply = rec["text"].strip()
placed = dock._rigid(reply, b[:, 1])
q = dock.dockq(a[:, 1], placed, b_true[:, 1])
sc = pd.read_csv("results/dock_pose/scored.tsv", sep="\t")
row = sc[(sc.model == MODEL) & (sc.pdb == PDB) & (sc.fmt == "pdb_pose") & (sc.hints_n == N)].iloc[0]
assert abs(row.dockq - q["dockq"]) < 1e-6
left = dock.dockq(a[:, 1], b[:, 1], b_true[:, 1])["dockq"]

# the other answer form: chain B's C-alpha lines (results/dock, fmt pdb)
alt = next(r for r in map(json.loads, open(f"results/dock/{MODEL}.jsonl"))
           if r["pdb"] == PDB and r["fmt"] == "pdb" and r.get("hints_n") == N)
sd = pd.read_csv("results/dock/scored.tsv", sep="\t")
alt_q = float(sd[(sd.model == MODEL) & (sd.pdb == PDB) & (sd.fmt == "pdb") & (sd.hints_n == N)].iloc[0].dockq)
alt_ca = [ln for ln in alt["text"].splitlines() if ln.startswith("ATOM") and " CA " in ln and ln[21] == "B"]

# the 3D view, in a frame whose x axis runs from A toward the true B (camera looks down z)
frame = np.concatenate([a[:, 1], b_true[:, 1]])
c0 = frame.mean(0)
v = np.linalg.svd(frame - c0)[2]
x = b_true[:, 1].mean(0) - a[:, 1].mean(0)
x = x - np.dot(x, v[2]) * v[2]
x /= np.linalg.norm(x)
Ax = np.stack([x, np.cross(v[2], x), v[2]])  # rows: the frame's axes
F = lambda p: (np.asarray(p) - c0) @ Ax.T  # noqa: E731

# the model's rigid move, as dock._rigid reads it (R taken to the nearest rotation): placed = b R^T + t
# the placement shown: GPT-6.2 Sol's own-output PDB reply (results/dock, fmt pdb, 4 contacts), chain B's C-alphas
# as it wrote them. A cartoon needs a rigid body, so the animation moves B by the rigid move that best fits what it
# wrote (Kabsch on the C-alphas); the score is that of the coordinates as written.
pdb_ca = dock.placed_b(alt["text"], "pdb", b)
assert pdb_ca is not None
q_pdb = dock.dockq(a[:, 1], pdb_ca, b_true[:, 1])
assert abs(q_pdb["dockq"] - alt_q) < 1e-6 and q_pdb["dockq"] >= 0.23
ok = ~np.isnan(pdb_ca).any(1)
P0, Q0 = b[ok, 1], pdb_ca[ok]
pc, qc = P0.mean(0), Q0.mean(0)
U, _, Vt = np.linalg.svd((P0 - pc).T @ (Q0 - qc))
Rk = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt  # P0 @ Rk + ... fits Q0
R = Rk.T
t_ = qc - pc @ Rk
fit_rmsd = float(np.sqrt((((P0 @ R.T + t_) - Q0) ** 2).sum(1).mean()))
placed = b[:, 1] @ R.T + t_
cb = b[:, 1].mean(0)
Rf = Ax @ R @ Ax.T  # the rotation in the view frame, about B's centre
ang = float(np.degrees(np.arccos(np.clip((np.trace(Rf) - 1) / 2, -1, 1))))
w = np.array([Rf[2, 1] - Rf[1, 2], Rf[0, 2] - Rf[2, 0], Rf[1, 0] - Rf[0, 1]])
axis = w / np.linalg.norm(w)
B_local = (b - cb) @ Ax.T  # B's backbone about its centre, as given (orientation of the view frame)
end = F(cb @ R.T + t_)
assert np.allclose(B_local[:, 1] @ Rf.T + end, F(placed), atol=1e-6)
# B as given, shown nearer: 18 A clear of A (instead of the real distance), to A's right
rad = lambda xyz: np.sqrt(((xyz - xyz.mean(0)) ** 2).sum(1)).max()  # noqa: E731
A_f = F(a)
start = A_f[:, 1].mean(0) + np.array([1.0, 0, 0]) * (rad(A_f[:, 1]) + rad(B_local[:, 1]) + 18)
# the true pose in the same terms, so the animation can move B from the complex to where it was given:
# F(b_true) = B_local @ Rt.T + ctrue
T0 = F(b_true)[:, 1]
ctrue = T0.mean(0)
U2, _, V2t = np.linalg.svd((B_local[:, 1] - B_local[:, 1].mean(0)).T @ (T0 - ctrue))
Rt = (U2 @ np.diag([1, 1, np.sign(np.linalg.det(U2 @ V2t))]) @ V2t).T
assert np.allclose((B_local[:, 1] - B_local[:, 1].mean(0)) @ Rt.T + ctrue, T0, atol=0.05)
assert np.allclose(B_local[:, 1].mean(0), 0, atol=1e-6)
angT = float(np.degrees(np.arccos(np.clip((np.trace(Rt) - 1) / 2, -1, 1))))
wT = np.array([Rt[2, 1] - Rt[1, 2], Rt[0, 2] - Rt[2, 0], Rt[1, 0] - Rt[0, 1]])
axisT = wT / np.linalg.norm(wT)
assert angT < 175, angT  # the axis from the antisymmetric part is well defined
away = float(np.linalg.norm(cb - a[:, 1].mean(0)))

r2 = lambda xyz: np.round(xyz, 2).tolist()  # noqa: E731
data = {
    "A": r2(A_f), "namesA": na, "B": r2(B_local), "namesB": nb, "Btrue": r2(F(b_true)),
    "start": r2(start), "end": r2(end), "axis": r2(axis), "angle": round(ang, 2),
    "ctrue": r2(ctrue), "rA": round(float(rad(A_f[:, 1])), 1), "rB": round(float(rad(B_local[:, 1])), 1), "axisT": np.round(axisT, 5).tolist(), "angleT": round(angT, 3),
    "model": NAME, "dockq": f"{alt_q:.2f}", "left": f"{left:.2f}", "fit": f"{fit_rmsd:.1f}",
    "written": int(ok.sum()), "nB": len(nb),
}
cap = (f"PDB {PDB}, a new dimer, as backbone cartoons; the shadow is the true B. B was given {away:.0f} Å from A, center to center, "
       f"and is shown nearer here. {NAME}, given {len(given)} pairs of residues in contact, wrote {int(ok.sum())} of B's {len(nb)} C-alpha lines; B moves to the rigid fit of them (within "
       f"{fit_rmsd:.1f} Å). DockQ is acceptable from 0.23; B left where it was given would score {left:.2f}. Below, we also ask for just "
       f"the rigid move (R, t).")
write("task_dock", "body", data, cap, template="blog/build/task_dock_template.html")
print(json.dumps({"lines": len(lines), "hints": [(i + 1, j + 1) for i, j in given], "dockq": round(q["dockq"], 3),
                  "left": round(left, 3), "alt_dockq": round(alt_q, 3), "alt_lines": len(alt_ca), "angle": round(ang, 1), "away": round(away, 1), "fit_rmsd": round(fit_rmsd, 2), "written": int(ok.sum())}, indent=1))
