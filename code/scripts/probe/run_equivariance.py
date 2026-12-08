"""SE(3) equivariance of next-residue prediction -> results/equivariance/<model>.jsonl. Paid with --run.

Design (proposed by a colleague): for each structure x, K random rigid motions g_k = (R_k, t_k); the
model's prediction f(g_k x) is mapped back with g_k^-1, and the back-mapped predictions are compared
with each other and with f(x). Two noise floors: the identity run K times (run-to-run noise) and K
text-only perturbations that change the file but not the geometry (atom serials shifted, B-factors
redrawn). Structures: experiment 1's 71 proteins, the first of its three cuts; PDB format.

    uv run python scripts/probe/run_equivariance.py x                       # counts and a prompt
    uv run python scripts/probe/run_equivariance.py claude-fable-5-2,claude-opus-5-5 --run
"""

import random
import sys
import zlib
from pathlib import Path

import numpy as np

from structure_probe import formats, probe
from structure_probe.structure import Chain, random_pose

K = 8
PER_TIER = {"famous": 9, "old": 40, "recent": 22}


def cut(ch, pdb: str) -> int:
    return sorted(random.Random(pdb).sample(range(10, len(ch) - 10), 3))[0]


def motion(pdb: str, i: int) -> tuple[np.ndarray, np.ndarray]:
    return random_pose(zlib.crc32(f"{pdb}:eq:{i}".encode()))


def moved(ch: Chain, R: np.ndarray, t: np.ndarray) -> Chain:
    centre = ch.xyz[:, 1].mean(0)
    return Chain(ch.pdb, ch.chain, ch.names, (ch.xyz - centre) @ R.T + t, ch.b, ch.auth)


def back(pred: np.ndarray, ch: Chain, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    return (pred - t) @ R + ch.xyz[:, 1].mean(0)


def text_variant(ch: Chain, k: int, seed: int) -> str:
    """The as-filed context with atom serials shifted and B-factors redrawn: same geometry, new text."""
    rng = np.random.default_rng(seed)
    shift, rows, serial = int(rng.integers(100, 5000)), [], 1
    for i in range(k):
        for j, atom in enumerate(("N", "CA", "C", "O")[: 3 if i == k - 1 else 4]):
            rows.append(formats.pdb_line(serial + shift, atom, ch.names[i], i + 1, ch.xyz[i, j], float(rng.uniform(5, 80))))
            serial += 1
    return "\n".join(rows)


def cases() -> list[dict]:
    out = []
    for s in probe.chosen(PER_TIER):
        ch = probe.chain_of(s)
        k = cut(ch, s.pdb)
        meta = {"pdb": s.pdb, "tier": s.tier, "k": k}
        for i in range(K):
            out.append({"id": f"{s.pdb}:orig:{i}", **meta, "cond": "orig", "rep": i,
                        "prompt": probe.prompt_a(formats.write(ch, k, "pdb"), "pdb", k)})
            out.append({"id": f"{s.pdb}:text:{i}", **meta, "cond": "text", "rep": i,
                        "prompt": probe.prompt_a(text_variant(ch, k, zlib.crc32(f"{s.pdb}:text:{i}".encode())), "pdb", k)})
            R, t = motion(s.pdb, i)
            out.append({"id": f"{s.pdb}:rot:{i}", **meta, "cond": "rot", "rep": i,
                        "prompt": probe.prompt_a(formats.write(moved(ch, R, t), k, "pdb"), "pdb", k)})
    return out


if __name__ == "__main__":
    cs = cases()
    print(f"{len(cs)} prompts, {len({c['pdb'] for c in cs})} structures, {probe.prompt_tokens(cs):,} prompt tokens (o200k)")
    if "--run" not in sys.argv:
        print(cs[1]["prompt"][:700])
        raise SystemExit("dry run; pass --run")
    for m in sys.argv[1].split(","):
        probe.run(cs, m, Path(f"results/equivariance/{m}.jsonl"), 8000)  # as results/a; Fable and Opus 5.5 ran at 2000 (replies ~200)
