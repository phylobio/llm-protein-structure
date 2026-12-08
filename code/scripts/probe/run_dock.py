"""Docking: find the interface (level 1), put chain B back with four contacts given (2) or none (3),
in four formats -> results/dock[_pilot]/<model>.jsonl. Paid with --run.
--old: the memory control, old famous and obscure dimers (data/dimers_old.tsv), scene and PDB only
-> results/dock_old/<model>.jsonl, with the rigid move (R, t) as the output for PDB and scene inputs as well.
--pose: the 44 new dimers, each format in, the same rigid move (R, t) out -> results/dock_pose/<model>.jsonl.
--scene-bb: the 44 new dimers in the scene_bb format only (the scene's hierarchy, the PDB's N, CA, C, O to
0.001 A), same cases as the main run -> results/dock/<model>.jsonl (appended beside the other formats).
--full: the 44 new dimers, both chains as PDB with all heavy atoms, the rigid move (R, t) out, with the
contact counts in --hints (default 0,4) -> results/dock_full/<model>.jsonl.

    uv run python scripts/probe/run_dock.py x --pilot
    uv run python scripts/probe/run_dock.py claude-opus-5-5,gpt-6.2-sol --pilot --run
    uv run python scripts/probe/run_dock.py claude-fable-5-2,claude-opus-5-5,gpt-6.2-sol,muse-spark-1.3 --old --run
"""

import sys
import zlib
from pathlib import Path

import pandas as pd

from structure_probe import dock, probe
from structure_probe.rcsb import FILES

FORMATS = ("pdb", "scene", "usd_tree", "blender")


HINTS = (0, 1, 2, 4)  # contact pairs given when putting B back; fewer are the first ones of the four


OLD = "--old" in sys.argv or any("dock_old" in a for a in sys.argv)  # the scorer passes the results dir
POSE = "--pose" in sys.argv  # same output for every input format: separates reading a format from writing it
FULL = "--full" in sys.argv or any("dock_full" in a for a in sys.argv)
if OLD:
    FORMATS = ("pdb", "scene", "pdb_pose", "scene_pose")
elif FULL:
    FORMATS = ("pdb_full_pose",)
    HINTS = tuple(int(v) for v in next((a.split("=")[1] for a in sys.argv if a.startswith("--hints=")), "0,4").split(","))
elif "--scene-bb" in sys.argv:
    FORMATS = ("scene_bb",)
elif POSE:
    FORMATS = ("pdb_pose", "scene_pose", "usd_tree_pose", "blender_pose")


def complexes(pilot: bool):
    if OLD:
        df = pd.read_csv("data/dimers_old.tsv", sep="\t").sort_values(["tier", "pdb"])
    else:
        df = pd.read_csv("data/dimers.tsv", sep="\t").sort_values("pdb")
    if not pilot and not OLD:  # the full run: complexes neither of whose chains has an earlier PDB relative at 50%
        df = df[(df.relatives_a == 0) & (df.relatives_b == 0)]
    if pilot:  # 7 hetero and 3 homo dimers, spread over the list
        df = pd.concat([df[df.kind == "hetero"].iloc[::max(1, (df.kind == "hetero").sum() // 7)].head(7),
                        df[df.kind == "homo"].iloc[::max(1, (df.kind == "homo").sum() // 3)].head(3)])
    for s in df.itertuples():
        chains = {c[0]: c for c in dock.read_chains(str(FILES / f"{s.pdb}.cif"))}
        (_, na, xa), (_, nb, xb) = chains[s.chain_a], chains[s.chain_b]
        seed = zlib.crc32(s.pdb.encode())
        a, b, b_true = dock.take_apart(xa, xb, seed)
        yield s, na, a, nb, b, b_true, seed


def full_text(s, na, a, nb, b, seed) -> str:
    """Both chains with all heavy atoms, moved as take_apart moved their backbones; the backbone atoms
    are the backbone arrays themselves, so they match the backbone PDB exactly."""
    full = {c[0]: c for c in dock.read_chains_full(str(FILES / f"{s.pdb}.cif"))}
    bb = {c[0]: c[2] for c in dock.read_chains(str(FILES / f"{s.pdb}.cif"))}
    (_, _, ata, fa0), (_, _, atb, fb0) = full[s.chain_a], full[s.chain_b]
    a2, b2, _, fa, fb = dock.take_apart_full(bb[s.chain_a], ata, fa0, bb[s.chain_b], atb, fb0, seed)
    assert (a2 == a).all() and (b2 == b).all()
    return dock.write_pdb_full([("A", na, ata, fa), ("B", nb, atb, fb)])


def cases(pilot: bool) -> list[dict]:
    """Pilot: level 1 (interface), 2 (four contacts given) and 3 (none). Full: level 1, then putting B
    back with each number of contacts in HINTS (level 2 with hints_n contacts; 0 = blind)."""
    out = []
    for s, na, a, nb, b, b_true, seed in complexes(pilot):
        given = dock.hints(a, b_true, 4, seed)
        meta = {"pdb": s.pdb, "kind": s.kind, "seed": seed, "relatives": int(s.relatives_a > 0) + int(s.relatives_b > 0),
                **({"tier": s.tier} if OLD else {})}
        for fmt in FORMATS:
            text = (full_text(s, na, a, nb, b, seed) if fmt == "pdb_full_pose"
                    else dock.WRITE[fmt.removesuffix(dock.POSE)]([("A", na, a), ("B", nb, b)]))
            if pilot:
                for level in (1, 2, 3):
                    out.append({"id": f"{s.pdb}:{fmt}:{level}", **meta, "fmt": fmt, "level": level, "hints": given,
                                "prompt": dock.prompt(text, fmt, level, given)})
                continue
            if not fmt.endswith(dock.POSE):  # its interface question is the base format's
                out.append({"id": f"{s.pdb}:{fmt}:iface", **meta, "fmt": fmt, "level": 1, "hints": [], "hints_n": None,
                            "prompt": dock.prompt(text, fmt, 1)})
            for n in HINTS:
                out.append({"id": f"{s.pdb}:{fmt}:h{n}", **meta, "fmt": fmt, "level": 2 if n else 3, "hints": given[:n],
                            "hints_n": n, "prompt": dock.prompt(text, fmt, 2 if n else 3, given[:n])})
    return out


WORKERS = int(next((a.split("=")[1] for a in sys.argv if a.startswith("--workers=")), "8"))

if __name__ == "__main__":
    pilot = "--pilot" in sys.argv
    cs = cases(pilot)
    print(f"{len(cs)} prompts, {len({c['pdb'] for c in cs})} complexes, {probe.prompt_tokens(cs):,} prompt tokens (o200k)")
    if "--run" not in sys.argv:
        print(cs[4]["prompt"][:1800])
        raise SystemExit("dry run; pass --run")
    for m in sys.argv[1].split(","):
        probe.run(cs, m, Path(f"results/dock{'_old' if OLD else '_full' if FULL else '_pose' if POSE else '_pilot' if pilot else ''}/{m}.jsonl"), 32000, WORKERS)
