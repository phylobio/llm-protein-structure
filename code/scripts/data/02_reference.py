"""Reference backbones for the k-nearest-neighbour baseline -> data/reference_angles.npz, data/reference_names.npz. Free.

300 X-ray chains from the same search as the obscure tier (released 2018-2021, one protein entity,
2.0 A or better), none of them in the test set. None is within 90% identity of an obscure test
protein (those have no such relative in the PDB), and the new test proteins have no earlier PDB
relative at 50% identity.

    uv run python scripts/data/02_reference.py
"""

import random

import numpy as np
import pandas as pd

from structure_probe.rcsb import FILES, download, old_candidates
from structure_probe.structure import internal, read

N_REF = 300

test = set(pd.read_csv("data/structures.tsv", sep="\t").pdb)
pool = [p for p in old_candidates() if p not in test]
random.Random(1).shuffle(pool)
chains, names = {}, {}
for pdb in pool:
    if not download(pdb):
        continue
    try:
        ch = read(str(FILES / f"{pdb}.cif"), pdb)
    except Exception:
        continue
    if len(ch) < 40:
        continue
    ang = internal(ch.xyz)
    chains[pdb] = np.stack([ang[:, 0], ang[:, 2]], 1)  # phi, psi per residue
    names[pdb] = np.array(ch.names)
    if len(chains) == N_REF:
        break
np.savez_compressed("data/reference_angles.npz", **chains)
np.savez_compressed("data/reference_names.npz", **names)  # the amino acids, for the named baseline
print(len(chains), "reference chains,", sum(len(v) for v in chains.values()), "residues")
