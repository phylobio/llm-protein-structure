"""Experiment C: write the rest of the backbone in chunks, with and without the sequence
-> results/c/<model>.jsonl. Paid with --run.

Structures: the first 15 obscure and 15 new proteins of data/structures.tsv at most 120 residues
long, rotated as in experiment A.

    uv run python scripts/probe/run_c.py claude-opus-5-5 --check --run   # 2 structures, to look at
    uv run python scripts/probe/run_c.py claude-opus-5-5,claude-fable-5-2 --run
    uv run python scripts/probe/run_c.py claude-fable-5-2 --new --run          # new proteins only
"""

import sys
from pathlib import Path

import pandas as pd

from structure_probe import probe, rollout
from structure_probe.structure import posed

N_PER_TIER, MAX_LEN = 15, 120


def chains_new() -> list:
    """Every new protein (released after the cutoff) of at most 150 residues: the recent tier of
    data/structures.tsv and data/recent_more.tsv (scripts/data/03_recent_more.py)."""
    df = pd.concat([probe.structures().query("tier == 'recent'"), pd.read_csv("data/recent_more.tsv", sep="\t")])
    return [(s.pdb, "recent", posed(probe.chain_of(s), probe.pose_seed(s.pdb))) for s in df[df.length <= 150].itertuples()]


def chains(orig: bool = False) -> list:
    """orig: the deposited coordinates instead of the rotated ones."""
    df = probe.structures()
    out = []
    for tier in ("old", "recent"):
        for s in df[(df.tier == tier) & (df.length <= MAX_LEN)].head(N_PER_TIER).itertuples():
            ch = probe.chain_of(s)
            out.append((s.pdb, tier, ch if orig else posed(ch, probe.pose_seed(s.pdb))))
    return out


if __name__ == "__main__":
    new = "--new" in sys.argv  # all new proteins up to 150 residues -> results/c_new
    orig = "--orig" in sys.argv  # deposited coordinates, given the sequence only -> results/c_orig
    items = chains_new() if new else chains(orig)
    check = "--check" in sys.argv
    if check:
        items = items[:1] + items[N_PER_TIER:N_PER_TIER + 1]
    print(len(items), "structures,", sum(len(c) - rollout.K_C for _, _, c in items), "residues to write per condition")
    if "--run" not in sys.argv:
        raise SystemExit("dry run; pass --run")
    for m in sys.argv[1].split(","):
        tag = "_check" if check else "_new" if new else "_orig" if orig else ""
        rollout.run(items, m, Path(f"results/c{tag}/{m}.jsonl"), conds=(True,) if orig else (True, False))
