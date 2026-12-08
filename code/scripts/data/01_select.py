"""The structure set, three tiers -> data/structures.tsv. Free (RCSB APIs; files cached in data/cache).

- famous: textbook structures with many copies on the web (positive control for recall);
- old: obscure X-ray structures released 2018-2021, long before every model's cutoff: one polymer
  entity, a protein, resolution 2.0 A or better, a gap-free chain of 60-150 standard residues, and
  no other PDB entry at 90% sequence identity (so the structure was published once);
- recent: released from 2026-08-01, after the models' cutoffs, from llm-bioseq-probe's screened
  contact-map candidates (gap-free X-ray chains of 60-150 residues), with no earlier PDB entry at
  50% identity or more, one per sequence cluster. Their sequences, and often an AlphaFold DB model,
  were public before; their coordinates were not.

    uv run python scripts/data/01_select.py
"""

import gzip
import random
import shutil
from pathlib import Path

import pandas as pd

from structure_probe.rcsb import FILES, download, entry_info, old_candidates, relatives, row

SIBLING = Path("/home/tuxm/Project/llm-bioseq-probe")
FAMOUS = ["1CRN", "1UBQ", "4PTI", "2LZM", "1LYZ", "1A6M", "1PGA", "1ENH", "4HHB", "1BNA"]  # 1BNA is DNA: skipped by the protein filter
N_OLD, N_RECENT = 40, 25
SEED = 0

rows = []
for pdb in FAMOUS:
    r = row(pdb, "famous", **entry_info(pdb))
    if r and r["length"] >= 40:
        rows.append(r)

cands = pd.read_csv(SIBLING / "data/contact_map_candidates.tsv", sep="\t")
cands = cands[cands.pdb_best_identity.fillna(0) < 0.5].sort_values(["cluster", "resolution"]).groupby("cluster").head(1)
for c in cands.itertuples():
    src = SIBLING / f"data/contact_map/cif/{c.pdb}.cif.gz"
    FILES.mkdir(parents=True, exist_ok=True)
    if src.exists() and not (FILES / f"{c.pdb}.cif").exists():
        with gzip.open(src) as f, open(FILES / f"{c.pdb}.cif", "wb") as g:
            shutil.copyfileobj(f, g)
    r = row(c.pdb, "recent", released=c.released, title=c.title, organism=c.organism, sequence=c.sequence,
            pdb_best_identity=c.pdb_best_identity, afdb_models=c.afdb_models)
    if r and 60 <= r["length"] <= 150:
        rows.append(r)
    if sum(x["tier"] == "recent" for x in rows) == N_RECENT:
        break

old = old_candidates()
print(len(old), "old candidates")
random.Random(SEED).shuffle(old)
for pdb in old:
    info = entry_info(pdb)
    if any(w in (info["title"] + info["organism"]).lower() for w in ("de novo", "design", "synthetic")):
        continue
    r = row(pdb, "old", **info)
    if not r or not 60 <= r["length"] <= 150 or relatives(r["sequence"], 0.9) > 1:
        continue
    rows.append(r)
    if sum(x["tier"] == "old" for x in rows) == N_OLD:
        break

out = pd.DataFrame(rows)
out.to_csv("data/structures.tsv", sep="\t", index=False)
print(out.groupby("tier").length.describe())
