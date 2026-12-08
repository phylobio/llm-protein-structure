import json
from pathlib import Path

import numpy as np
import pytest

from structure_probe import dock
from structure_probe.structure import read

FILES = Path(__file__).parents[1] / "data/cache/files"


@pytest.fixture(scope="module")
def pair():
    ch = read(str(FILES / "1UBQ.cif"), "1UBQ")  # a stand-in "dimer": ubiquitin cut in two
    xyz = ch.xyz
    return ch.names[:40], xyz[:40], ch.names[40:], xyz[40:]


@pytest.mark.parametrize("fmt", ["pdb", "scene", "usd_tree", "blender"])
def test_putting_b_back_with_the_true_pose_scores_one(pair, fmt):
    na, xa, nb, xb = pair
    a, b, b_true = dock.take_apart(xa, xb, 5)
    if fmt == "pdb":
        reply = dock.write_pdb([("B", nb, b_true)])
    else:  # the true pose of B's chain frame, written as the model would
        text = dock.WRITE[fmt]([("A", na, a), ("B", nb, b_true)])
        if fmt == "scene":
            reply = "\n".join(line for line in text.splitlines() if line.startswith("B "))
        elif fmt == "usd_tree":
            reply = text.split('def Xform "B"')[1]
        else:
            reply = next(line for line in text.splitlines() if line.startswith('chain("B"'))
    pred = dock.placed_b(reply, fmt, b)
    s = dock.dockq(a[:, 1], pred, b_true[:, 1])
    assert s["lrms"] < 0.2 and s["fnat"] > 0.95 and s["dockq"] > 0.9


def test_b_left_where_given_scores_low(pair):
    na, xa, nb, xb = pair
    a, b, b_true = dock.take_apart(xa, xb, 5)
    s = dock.dockq(a[:, 1], b[:, 1], b_true[:, 1])
    assert s["fnat"] == 0 and s["dockq"] < 0.2


def test_pdb_pose_reads_the_rigid_move():
    rng = np.random.default_rng(0)
    b = rng.normal(size=(20, 4, 3)) * 10
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    q *= np.sign(np.linalg.det(q))
    t = np.array([1.0, -2.0, 30.0])
    reply = "thinking...\n" + json.dumps({"R": q.round(6).tolist(), "t": t.tolist()})
    assert np.allclose(dock.placed_b(reply, "pdb_pose", b), b[:, 1] @ q.T + t, atol=1e-4)
    assert dock.placed_b("no pose here", "pdb_pose", b) is None


def test_hierarchical_placements_written_inside_prose(pair):
    """Seen in replies: the scene row after a noted id or followed by a sentence; the Blender call in markdown."""
    na, xa, nb, xb = pair
    a, b, b_true = dock.take_apart(xa, xb, 5)
    scene_text = dock.write_scene([("A", na, a), ("B", nb, b_true)])
    row = next(line for line in scene_text.splitlines() if line.startswith("B ")).split(maxsplit=1)[1]
    call = next(line for line in dock.write_blender([("A", na, a), ("B", nb, b_true)]).splitlines() if line.startswith('chain("B"'))
    for fmt, reply in (("scene", f"B (new row): {row}"), ("scene", f"Chain B's new row is **B {row}**. This is a guess."),
                       ("blender", f"**Answer:** `{call}`\n\nThis is a rough estimate.")):
        assert dock.dockq(a[:, 1], dock.placed_b(reply, fmt, b), b_true[:, 1])["lrms"] < 0.2
    assert dock.placed_b(f"B {row} 1.0", "scene", b) is None  # ten numbers: not a row


def test_full_atom_pdb_backbone_matches_the_backbone_pdb():
    """The full-atom input moves side chains with their chains; its backbone atoms are the backbone input's, digit for digit."""

    (_, names, xyz), = dock.read_chains(str(FILES / "1UBQ.cif"))
    (_, names_f, atoms, full), = dock.read_chains_full(str(FILES / "1UBQ.cif"))
    assert names_f == names and full.shape[0] > 4 * len(names)
    rows = dock.backbone_rows(atoms)
    assert np.array_equal(full[rows], xyz)
    cut, cut_atoms = 40, sum(len(r) for r in atoms[:40])
    a, b, _, fa, fb = dock.take_apart_full(xyz[:cut], atoms[:cut], full[:cut_atoms], xyz[cut:], atoms[cut:], full[cut_atoms:], 5)
    bb = dock.write_pdb([("A", names[:cut], a), ("B", names[cut:], b)])
    fl = dock.write_pdb_full([("A", names[:cut], atoms[:cut], fa), ("B", names[cut:], atoms[cut:], fb)])
    key = lambda ln: (ln[21], ln[22:26], ln[12:16].strip())  # noqa: E731
    want = {key(ln): ln[30:54] for ln in bb.splitlines() if ln.startswith("ATOM")}
    got = {key(ln): ln[30:54] for ln in fl.splitlines() if ln.startswith("ATOM") and ln[12:16].strip() in ("N", "CA", "C", "O")}
    assert got == want
    # side chains moved with their chain: a CB keeps its distance to its CA
    i = next(k for k, r in enumerate(atoms[:cut]) if any(n == "CB" for n, _ in r))
    k0 = sum(len(r) for r in atoms[:i])
    cb = k0 + [n for n, _ in atoms[i]].index("CB")
    assert np.isclose(np.linalg.norm(fa[cb] - a[i, 1]), np.linalg.norm(full[cb] - xyz[i, 1]))


def test_scene_bb_round_trips_a_real_dimer_to_pdb_precision():
    """scene_bb rebuilt to absolute coordinates gives the backbone the PDB input writes, within ~0.002 A,
    and B's chain row read back as a placement puts B where it is."""
    import zlib

    import pandas as pd

    s = pd.read_csv(Path(__file__).parents[1] / "data/dimers.tsv", sep="\t").sort_values("pdb").iloc[0]
    chains = {c[0]: c for c in dock.read_chains(str(FILES / f"{s.pdb}.cif"))}
    (_, na, xa), (_, nb, xb) = chains[s.chain_a], chains[s.chain_b]
    a, b, _ = dock.take_apart(xa, xb, zlib.crc32(s.pdb.encode()))
    text = dock.WRITE["scene_bb"]([("A", na, a), ("B", nb, b)])
    got = dock.read_scene(text)
    err = max(np.abs(np.array([got[c][i + 1] for i in range(len(x))]) - x.round(3)).max() for c, x in (("A", a), ("B", b)))
    assert err < 0.002, err
    loc = dock.chain_local(text, "B")
    c0, R0 = dock.chain_frame(b[:, 1])
    assert np.abs(np.array([loc[i + 1] for i in range(len(b))]) - (b[:, 1] - c0) @ R0).max() < 0.01
    row = next(ln for ln in text.splitlines() if ln.startswith("B "))
    assert np.abs(dock.placed_b(row, "scene_bb", b) - b[:, 1]).max() < 0.01
