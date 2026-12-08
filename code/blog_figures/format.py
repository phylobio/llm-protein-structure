"""Data for blog/figs/format.html: one real dimer written by the experiment's own writers as PDB and
as a scene, for a few rigid moves of chain B.

- Dimer: the smallest of the 44 new dimers (data/dimers.tsv, no earlier relative of either chain),
  taken apart exactly as in scripts/probe/run_dock.py (dock.take_apart with seed crc32(pdb)). State 0
  is chain B as given to the model; the last state is B back in its place; the states between are
  even steps of the same rigid move (rotation about B's C-alpha centre, slerp, plus translation).
  Texts come from dock.write_pdb and dock.write_scene; the script checks which lines change.

    uv run python blog/build/format.py
"""

import json
import re
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import tiktoken
from scipy.spatial.transform import Rotation, Slerp

from structure_probe import dock
from structure_probe.rcsb import FILES

FRAG = Path("blog/figs/format.html")
STEPS = 4  # moves from "as given" to "back in place"
ENC = tiktoken.get_encoding("o200k_base")

# --- the dimer ----------------------------------------------------------------------------------
d = pd.read_csv("data/dimers.tsv", sep="\t")
d = d[(d.relatives_a == 0) & (d.relatives_b == 0)]
s = d.assign(n=d.len_a + d.len_b).sort_values(["n", "pdb"]).iloc[0]
chains = {c[0]: c for c in dock.read_chains(str(FILES / f"{s.pdb}.cif"))}
(_, na, xa), (_, nb, xb) = chains[s.chain_a], chains[s.chain_b]
a, b, b_true = dock.take_apart(xa, xb, zlib.crc32(s.pdb.encode()))

# the rigid move that takes B as given to B in place, about B's C-alpha centre
c0, c1 = b[:, 1].mean(0), b_true[:, 1].mean(0)
P, Q = (b - c0).reshape(-1, 3), (b_true - c1).reshape(-1, 3)
U, _, Vt = np.linalg.svd(P.T @ Q)
R = (U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt).T  # Q ~ P @ R.T
assert np.abs(P @ R.T - Q).max() < 1e-6
slerp = Slerp([0, 1], Rotation.from_matrix([np.eye(3), R]))
fs = np.linspace(0, 1, STEPS + 1)
states = [(b - c0) @ slerp([f]).as_matrix()[0].T + c0 + f * (c1 - c0) for f in fs]
states[-1] = b_true

pdb_texts = [dock.write_pdb([("A", na, a), ("B", nb, bk)]).splitlines() for bk in states]
scene_texts = [dock.write_scene([("A", na, a), ("B", nb, bk)]).splitlines() for bk in states]
assert len({len(t) for t in pdb_texts}) == 1 and len({len(t) for t in scene_texts}) == 1


def changed(texts):
    return sorted({i for t in texts[1:] for i, (x, y) in enumerate(zip(texts[0], t)) if x != y})


pdb_changed, scene_changed = changed(pdb_texts), changed(scene_texts)
b_start = next(i for i, ln in enumerate(pdb_texts[0]) if ln[21:22] == "B")
b_lines = [i for i, ln in enumerate(pdb_texts[0]) if ln.startswith("ATOM") and ln[21:22] == "B"]
assert pdb_changed == b_lines, "every chain-B coordinate line, and only those, changes"
b_row = next(i for i, ln in enumerate(scene_texts[0]) if ln.startswith("B "))
# Besides B's row, a coordinate within rounding of zero can flip its sign ("0.0" to "-0.0") as B's frame is
# recomputed after the move; the value is the same. Any other change inside B would stop the build.
zero = lambda t: [re.sub(r"-(0\.0+)(?!\d)", r"\1", ln) for ln in t]  # noqa: E731
sign_only = [i for i in scene_changed if i != b_row]
assert changed([zero(t) for t in scene_texts]) == [b_row]
if sign_only:
    print(f"scene lines {sign_only} differ between states only by the sign of a zero (-0.0 vs 0.0)")

# PDB: every line, drawn as a glyph; the real text (B as given) is kept for hover. Chain A and TER as written,
# chain B as a prefix, coordinates and a suffix.
pdb = {
    "a": pdb_texts[0][:b_start],  # chain A's lines and its TER
    "pre": [pdb_texts[0][i][:30] for i in b_lines],
    "post": pdb_texts[0][b_lines[0]][54:-1],  # the same on every line, then the element (atom name's first letter)
    "xyz": "".join(pdb_texts[0][i][30:54] for i in b_lines),  # chain B as given
    "tail": pdb_texts[0][b_lines[-1] + 1:],
    "n_lines": len(pdb_texts[0]),
    "tokens": len(ENC.encode("\n".join(pdb_texts[0]))),
}
assert b_lines == list(range(b_start, b_start + len(b_lines)))
for t in pdb_texts:  # the hover text is exactly the writer's
    assert all(p + t[i][30:54] + pdb["post"] + p[13] == t[i] for i, p in zip(b_lines, pdb["pre"]))  # same frame on every state

# scene: the chains table, then per chain its elements (frames) and, per element, how many residues sit in it
st = scene_texts[0]
starts = [i for i, ln in enumerate(st) if re.fullmatch(r"chain \w+", ln)]
chains_out = []
for k, i in enumerate(starts):
    j = starts[k + 1] if k + 1 < len(starts) else len(st)
    blk = st[i:j]
    r0 = blk.index("residues (C-alpha in its element's frame)")
    els = [ln for ln in blk[3:r0] if re.match(r"S\d+ [HEL] ", ln)]
    assert len(els) == r0 - 3
    n_res = [int(e.split()[3]) - int(e.split()[2]) + 1 for e in els]
    assert sum(n_res) == len(blk) - r0 - 1 - len(els)  # one line per element id, one per residue
    chains_out.append({"id": blk[0].split()[1], "elements": els, "n_res": n_res,
                       "res_example": blk[r0 + 2]})
scene = {
    "head": st[:2],
    "a_row": st[2],
    "b_row": b_row,
    "b_text": st[b_row],
    "chains": chains_out,
    "n_lines": len(st),
    "tokens": len(ENC.encode("\n".join(st))),
}
assert st[2].startswith("A ") and b_row == 3

data = {"pdb_id": s.pdb, "len_a": int(len(na)), "len_b": int(len(nb)),
        "pdb": pdb, "scene": scene}
js = json.dumps(data, separators=(",", ":"))
html = FRAG.read_text()
html, n = re.subn(r"/\*DATA\*/.*?/\*END\*/", lambda _: f"/*DATA*/{js}/*END*/", html, flags=re.S)
assert n == 1
FRAG.write_text(html)

print(f"{s.pdb}: A {len(na)}, B {len(nb)} residues; PDB {pdb['n_lines']} lines, {pdb['tokens']} o200k tokens, "
      f"{len(b_lines)} change per move; scene {scene['n_lines']} lines, {scene['tokens']} o200k tokens, "
      f"1 changes per move ({len(sign_only)} more only by the sign of a zero). Embedded {len(js) / 1000:.1f} kB")
