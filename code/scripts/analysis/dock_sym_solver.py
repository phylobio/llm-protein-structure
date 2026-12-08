"""What the contacts give when a homodimer is assumed to be exactly 2-fold symmetric -> results/dock/sym_solver.tsv. Free.

A reviewer's point: in a C2 homodimer one contact (A i, B j) also gives its mate (A j, B i) and pins
the 2-fold axis, so the contact-only solver (dock_hint_solver.py) understates what one contact gives.

For each complex and number of contacts n (1, 2, 4), with the same pairs as the prompts (dock.hints,
same seeds):

- native: is the complex C2? Chain A superposed on chain B (residues matched by sequence): rotation
  angle, screw (translation along the axis) and RMSD.
- homodimers: B is placed as the 180-degree rotation of A about a free axis (direction u, a point c on
  it: 4 DOF). START starts (u random, perpendicular to the first contact's A i -> A j; c the mean
  midpoint of the contacts' A i, A j), each minimised by L-BFGS over (u, c) on the same loss as the
  contact-only solver: sum(max(0, d - 7)^2) over the given pairs + sum(max(0, 4 - d)^2) over C-alpha
  pairs across the chains. Exact symmetry makes each mate (A j, B i) as close as (A i, B j). The
  given B is then superposed on the symmetric image of A and refined locally on the same loss (B is
  not exactly A); a solution is kept if every given pair is within 8 A, no C-alpha pair is closer
  than 3.5 A, and the A -> B transform is still within 10 degrees of a 2-fold rotation. Picks among kept solutions, none of which use
  the native interface: random (reported as the share of kept solutions with DockQ >= 0.23, the
  chance level, as in hint_solver.tsv) and max-contacts (the most C-alpha pairs within 8 A across
  the chains, i.e. the most buried interface). Also the best kept DockQ (a ceiling on the search).
- heterodimers: the contact-only solver (new set: results/dock/hint_solver.tsv; famous/obscure: the
  same solver, run here).

    uv run python scripts/analysis/dock_sym_solver.py [--report]
"""

import difflib
import sys
import zlib
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

from structure_probe import dock

sys.path.insert(0, "scripts/probe")
import run_dock  # noqa: E402

START = 300
LEVELS = (1, 2, 4)


def kabsch(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """R, t minimising |x @ R.T + t - y|."""
    mx, my = x.mean(0), y.mean(0)
    u, _, vt = np.linalg.svd((x - mx).T @ (y - my))
    d = np.sign(np.linalg.det(vt.T @ u.T))
    R = vt.T @ np.diag([1, 1, d]) @ u.T
    return R, my - mx @ R.T


def match(na: list[str], nb: list[str]) -> np.ndarray:
    """For each residue of B, the index of the same residue in A by sequence alignment, or -1."""
    m = np.full(len(nb), -1)
    for blk in difflib.SequenceMatcher(None, na, nb, autojunk=False).get_matching_blocks():
        m[blk.b:blk.b + blk.size] = np.arange(blk.a, blk.a + blk.size)
    return m


def native_symmetry(ca_a, ca_bt, m) -> dict:
    jb = np.where(m >= 0)[0]
    R, t = kabsch(ca_a[m[jb]], ca_bt[jb])
    rmsd = float(np.sqrt(((ca_a[m[jb]] @ R.T + t - ca_bt[jb]) ** 2).sum(1).mean()))
    rv = Rotation.from_matrix(R).as_rotvec()
    angle = float(np.degrees(np.linalg.norm(rv)))
    screw = float(abs(t @ rv / np.linalg.norm(rv)))
    return {"matched": len(jb), "angle": angle, "screw": screw, "rmsd": rmsd}


def image(x: np.ndarray, p: np.ndarray) -> np.ndarray:
    """x turned 180 degrees about the line through p[3:] along p[:3]."""
    u = p[:3] / np.linalg.norm(p[:3])
    c = p[3:]
    return 2 * (c + ((x - c) @ u)[:, None] * u) - x


def contact_only(ca_a, ca_b, given, n, rng) -> list[tuple[float, int]]:
    """dock_hint_solver.py's search: (DockQ, inter-chain contacts) of each kept solution."""
    ca_b = ca_b - ca_b.mean(0)
    ia, ib = np.array([i for i, _ in given[:n]]), np.array([j for _, j in given[:n]])

    def place(p):
        return Rotation.from_rotvec(p[:3]).apply(ca_b) + p[3:]

    def loss(p):
        pb = place(p)
        d_h = np.linalg.norm(ca_a[ia] - pb[ib], axis=1)
        d = np.linalg.norm(ca_a[:, None] - pb[None], axis=-1)
        return (np.maximum(0, d_h - 7) ** 2).sum() + (np.maximum(0, 4 - d) ** 2).sum()

    out = []
    for R in Rotation.random(100, random_state=rng.integers(1 << 31)):
        t = ca_a[ia].mean(0) - R.apply(ca_b)[ib].mean(0)
        res = minimize(loss, np.concatenate([R.as_rotvec(), t]), method="L-BFGS-B", options={"maxiter": 200})
        out.append(place(res.x))
    return out


def symmetric(ca_a, ca_b, m, given, n, rng) -> list[np.ndarray]:
    """Placements of the given B, each superposed on a 2-fold image of A that minimises the loss."""
    pairs = [(i, m[j]) for i, j in given[:n] if m[j] >= 0]
    ia, ja = np.array([i for i, _ in pairs]), np.array([j for _, j in pairs])
    jb = np.where(m >= 0)[0]

    def loss(p):
        im = image(ca_a, p)
        d_h = np.linalg.norm(ca_a[ia] - im[ja], axis=1)
        d = np.linalg.norm(ca_a[:, None] - im[None], axis=-1)
        return (np.maximum(0, d_h - 7) ** 2).sum() + (np.maximum(0, 4 - d) ** 2).sum()

    w = ca_a[ia[0]] - ca_a[ja[0]]
    w = w / np.linalg.norm(w) if np.linalg.norm(w) > 0 else np.zeros(3)
    c0 = ((ca_a[ia] + ca_a[ja]) / 2).mean(0)
    out = []
    for _ in range(START):
        u = rng.normal(size=3)
        u -= (u @ w) * w
        res = minimize(loss, np.concatenate([u / np.linalg.norm(u), c0]), method="L-BFGS-B", options={"maxiter": 200})
        R, t = kabsch(ca_b[jb], image(ca_a, res.x)[m[jb]])
        out.append(polish(ca_a, ca_b @ R.T + t, given[:n]))
    return out


def polish(ca_a, pb0, given) -> np.ndarray:
    """A local rigid refinement of B on the contact-only loss: B is not exactly A, so its exact 2-fold
    placement can clash or miss a contact by an angstrom."""
    ia, ib = np.array([i for i, _ in given]), np.array([j for _, j in given])
    cen = pb0.mean(0)

    def place(p):
        return Rotation.from_rotvec(p[:3]).apply(pb0 - cen) + cen + p[3:]

    def loss(p):
        pb = place(p)
        d_h = np.linalg.norm(ca_a[ia] - pb[ib], axis=1)
        d = np.linalg.norm(ca_a[:, None] - pb[None], axis=-1)
        return (np.maximum(0, d_h - 7) ** 2).sum() + (np.maximum(0, 4 - d) ** 2).sum()

    return place(minimize(loss, np.zeros(6), method="L-BFGS-B", options={"maxiter": 50}).x)


def judge(ca_a, ca_bt, given, n, placements, m=None) -> list[tuple[float, int]]:
    """(DockQ, inter-chain contacts) of each kept placement; with m (symmetric solver), only those whose
    A -> B transform is within 10 degrees of a 2-fold rotation."""
    kept = []
    for pb in placements:
        d = np.linalg.norm(ca_a[:, None] - pb[None], axis=-1)
        if m is not None and native_symmetry(ca_a, pb, m)["angle"] < 170:
            continue
        if all(d[i, j] < 8 for i, j in given[:n]) and not (d < 3.5).any():
            kept.append((dock.dockq(ca_a, pb, ca_bt)["dockq"], int((d < dock.CONTACT).sum())))
    return kept


def summary(kept) -> dict:
    if not kept:
        return {"kept": 0, "random": np.nan, "maxc": np.nan, "maxc_dockq": np.nan, "best_dockq": np.nan}
    q = np.array([k[0] for k in kept])
    best_c = max(range(len(kept)), key=lambda k: (kept[k][1], -k))
    return {"kept": len(kept), "random": float((q >= 0.23).mean()), "maxc": float(q[best_c] >= 0.23),
            "maxc_dockq": float(q[best_c]), "best_dockq": float(q.max())}


def solve(case) -> list[dict]:
    tier, pdb, kind, na, a, nb, b, b_true, seed = case
    ca_a, ca_b, ca_bt = a[:, 1], b[:, 1], b_true[:, 1]
    m = match(na, nb)
    sym = native_symmetry(ca_a, ca_bt, m) if kind == "homo" else {}
    given = dock.hints(a, b_true, 4, seed)
    rows = []
    for n in LEVELS:
        rng = np.random.default_rng(zlib.crc32(f"{pdb}{n}".encode()))
        row = {"tier": tier, "pdb": pdb, "kind": kind, "hints_n": n, **sym}
        if tier != "new":
            row |= {f"co_{k}": v for k, v in summary(judge(ca_a, ca_bt, given, n, contact_only(ca_a, ca_b, given, n, rng))).items()}
        if kind == "homo":
            row |= {f"sym_{k}": v for k, v in summary(judge(ca_a, ca_bt, given, n, symmetric(ca_a, ca_b, m, given, n, rng), m)).items()}
        rows.append(row)
        print(pdb, n, {k: round(v, 2) if isinstance(v, float) else v for k, v in row.items() if k.startswith(("co_", "sym_"))}, flush=True)
    return rows


def cases():
    for old in (False, True):
        run_dock.OLD = old
        for s, na, a, nb, b, b_true, seed in run_dock.complexes(pilot=False):
            yield (s.tier if old else "new"), s.pdb, s.kind, na, a, nb, b, b_true, seed


def run() -> pd.DataFrame:
    with Pool(30) as pool:
        df = pd.DataFrame([r for rows in pool.map(solve, list(cases()), chunksize=1) for r in rows])
    hs = pd.read_csv("results/dock/hint_solver.tsv", sep="\t").rename(columns={"kept": "co_kept", "acceptable": "co_random", "dockq": "co_dockq"})
    df = df.merge(hs[["pdb", "hints_n", "co_kept", "co_random"]], on=["pdb", "hints_n"], how="left", suffixes=("", "_hs"))
    new = df.tier == "new"
    df.loc[new, "co_kept"], df.loc[new, "co_random"] = df.loc[new, "co_kept_hs"], df.loc[new, "co_random_hs"]
    df = df.drop(columns=["co_kept_hs", "co_random_hs"])
    df["c2"] = (df.angle >= 170) & (df.rmsd <= 3) & (df.screw <= 2)
    # all-dimer columns: the symmetric solver for homodimers, the contact-only solver for heterodimers
    homo = df.kind == "homo"
    df["all_random"] = np.where(homo, df.sym_random, df.co_random)
    df["all_maxc"] = np.where(homo, df.sym_maxc, df.co_random)
    df["sym_best"] = (df.sym_best_dockq >= 0.23).where(df.sym_best_dockq.notna())
    df.to_csv("results/dock/sym_solver.tsv", sep="\t", index=False)
    return df


def report(df: pd.DataFrame) -> None:
    nat = df[df.hints_n == 1]
    print("\nnative C2 (angle >= 170, RMSD <= 3 A, screw <= 2 A) among homodimers:")
    print(nat[nat.kind == "homo"].groupby("tier").agg(homo=("c2", "size"), c2=("c2", "sum"),
                                                     angle_median=("angle", "median"), rmsd_median=("rmsd", "median")).to_string())
    print(nat[nat.kind == "homo"][["tier", "pdb", "angle", "screw", "rmsd", "c2"]].round(1).to_string(index=False))
    f = lambda x: x.fillna(0).mean()  # noqa: E731  a complex with no kept solution counts as a miss
    for name, sub in [("homodimers", df[df.kind == "homo"]), ("all", df)]:
        print(f"\n% acceptable, {name}:")
        cols = ["co_random"] + (["sym_random", "sym_maxc", "sym_best"] if name == "homodimers" else ["all_random", "all_maxc"])
        print((sub.groupby(["tier", "hints_n"])[cols].agg(f) * 100).round(1).to_string())
    print("\n% acceptable, native-C2 homodimers only:")
    print((df[df.c2].groupby(["tier", "hints_n"])[["co_random", "sym_random", "sym_maxc", "sym_best"]].agg(f) * 100).round(1).to_string())


if __name__ == "__main__":  # --report: only the tables, from results/dock/sym_solver.tsv
    report(pd.read_csv("results/dock/sym_solver.tsv", sep="\t") if "--report" in sys.argv else run())
