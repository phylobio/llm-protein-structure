"""What the contacts alone give, solved rather than sampled -> results/dock/hint_solver.tsv. Free.

For each complex and number of contacts n (1, 2, 4): 100 starts from uniformly random orientations
of B (its contact residues' centre on chain A's); each minimises, over B's rotation and translation,
sum(max(0, d - 7)^2) over the given pairs + sum(max(0, 4 - d)^2) over C-alpha pairs across the
chains (L-BFGS). A solution is kept if every given pair is within 8 A and no C-alpha pair is closer
than 3.5 A. Reported: the share of kept solutions with DockQ >= 0.23 and their mean DockQ.

    uv run python scripts/analysis/dock_hint_solver.py
"""

import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

from structure_probe import dock

sys.path.insert(0, "scripts/probe")
from run_dock import complexes  # noqa: E402

START = 100
rng = np.random.default_rng(0)
rows = []
for s, na, a, nb, b, b_true, seed in complexes(pilot=False):
    ca_a, ca_b = a[:, 1], b[:, 1] - b[:, 1].mean(0)
    given = dock.hints(a, b_true, 4, seed)
    for n in (1, 2, 4):
        ia, ib = np.array([i for i, _ in given[:n]]), np.array([j for _, j in given[:n]])

        def place(p):
            return Rotation.from_rotvec(p[:3]).apply(ca_b) + p[3:]

        def loss(p):
            pb = place(p)
            d_h = np.linalg.norm(ca_a[ia] - pb[ib], axis=1)
            d = np.linalg.norm(ca_a[:, None] - pb[None], axis=-1)
            return (np.maximum(0, d_h - 7) ** 2).sum() + (np.maximum(0, 4 - d) ** 2).sum()

        kept = []
        for R in Rotation.random(START, random_state=rng.integers(1 << 31)):
            rv = R.as_rotvec()
            t = ca_a[ia].mean(0) - R.apply(ca_b)[ib].mean(0)
            res = minimize(loss, np.concatenate([rv, t]), method="L-BFGS-B", options={"maxiter": 200})
            pb = place(res.x)
            hint_ok = all(np.linalg.norm(ca_a[i] - pb[j]) < 8 for i, j in given[:n])
            clash = (np.linalg.norm(ca_a[:, None] - pb[None], axis=-1) < 3.5).any()
            if hint_ok and not clash:
                kept.append(dock.dockq(ca_a, pb, b_true[:, 1])["dockq"])
        rows.append({"pdb": s.pdb, "hints_n": n, "kept": len(kept),
                     "acceptable": float(np.mean(np.array(kept) >= 0.23)) if kept else np.nan,
                     "dockq": float(np.mean(kept)) if kept else np.nan})
        print(s.pdb, n, len(kept), rows[-1]["acceptable"], flush=True)
df = pd.DataFrame(rows)
df.to_csv("results/dock/hint_solver.tsv", sep="\t", index=False)
print(df.groupby("hints_n")[["kept", "acceptable", "dockq"]].agg(["mean", "count"]).round(3).to_string())
