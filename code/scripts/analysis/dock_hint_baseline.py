"""What the contacts alone give: random placements of B that satisfy the given contacts and do not
clash -> results/dock/hint_baseline.tsv. Free.

For each complex and number of contacts n (1, 2, 4): 500 uniformly random orientations of B; each
moved so its contact residues' centre sits on chain A's contact residues' centre, then pushed out
along the line between the chains' centres, 2 A at a time, until no C-alpha pair is closer than 3.8 A. Poses with
every given pair within 8 A are kept; reported: the share of kept poses with DockQ >= 0.23, and
their mean DockQ.

    uv run python scripts/analysis/dock_hint_baseline.py
"""

import sys

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from structure_probe import dock

sys.path.insert(0, "scripts/probe")
from run_dock import complexes  # noqa: E402


def random_rotations(n: int, rng) -> np.ndarray:
    q = rng.normal(size=(n, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q.T
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
                     np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
                     np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], 1)


rows = []
rng = np.random.default_rng(0)
for s, na, a, nb, b, b_true, seed in complexes(pilot=False):
    ca_a, ca_b = a[:, 1], b[:, 1] - b[:, 1].mean(0)
    tree = cKDTree(ca_a)
    given = dock.hints(a, b_true, 4, seed)
    for n in (1, 2, 4):
        g = given[:n]
        ia, ib = [i for i, _ in g], [j for _, j in g]
        kept, ok = [], []
        for R in random_rotations(500, rng):
            pb = ca_b @ R.T
            pb = pb + (ca_a[ia].mean(0) - pb[ib].mean(0))
            out = pb.mean(0) - ca_a.mean(0)
            out /= np.linalg.norm(out)
            for _ in range(40):
                if not tree.query_ball_point(pb, 3.8, return_length=True).any():
                    break
                pb = pb + 2 * out
            if all(np.linalg.norm(ca_a[i] - pb[j]) < 8 for i, j in g):
                q = dock.dockq(ca_a, pb, b_true[:, 1])["dockq"]
                kept.append(q)
        rows.append({"pdb": s.pdb, "hints_n": n, "kept": len(kept), "acceptable": float(np.mean(np.array(kept) >= 0.23)) if kept else np.nan,
                     "dockq": float(np.mean(kept)) if kept else np.nan})
df = pd.DataFrame(rows)
df.to_csv("results/dock/hint_baseline.tsv", sep="\t", index=False)
print(df.groupby("hints_n")[["kept", "acceptable", "dockq"]].mean().round(3).to_string())
