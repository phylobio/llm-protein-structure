"""Fold from sequence in five formats -> results/fold[_pilot]/<model>.jsonl. Paid with --run.

Proteins: the new ones of experiment C (released after the cutoff, up to 150 residues);
--pilot takes the first 8.

    uv run python scripts/probe/run_fold.py x --pilot
    uv run python scripts/probe/run_fold.py claude-opus-5-5,gpt-6.2-sol --pilot --run
"""

import sys
from pathlib import Path

from structure_probe import fold, probe, scene

sys.path.insert(0, "scripts/probe")
from run_c import chains_new  # noqa: E402

pilot = "--pilot" in sys.argv
items = chains_new()[:8] if pilot else chains_new()
cases = [{"id": f"{cid}:{fmt}", "pdb": cid, "fmt": fmt, "length": len(ch), "prompt": fold.prompt(ch.seq, fmt)}
         for cid, _, ch in items for fmt in scene.FORMATS]
print(f"{len(cases)} prompts, {len(items)} proteins, {probe.prompt_tokens(cases):,} prompt tokens (o200k)")
if "--run" not in sys.argv:
    print(cases[2]["prompt"][:2500])
    raise SystemExit("dry run; pass --run")
def done(case: dict, text: str) -> bool:
    """The reply reaches the chain's last residue."""
    return case["length"] in scene.decode(text, case["fmt"])


tag = "_pilot2" if pilot else ""  # pilot2: with continuation; the first pilot (single call) stays in results/fold_pilot
for m in sys.argv[1].split(","):
    probe.run_complete(cases, m, Path(f"results/fold{tag}/{m}.jsonl"), 48000, done)
