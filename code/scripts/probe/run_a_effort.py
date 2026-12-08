"""Experiment A at higher reasoning effort: PDB only, the 41 new proteins (data/structures.tsv's recent tier
and data/recent_more.tsv), all 3 cuts, the same prompts as results/a -> results/a_effort/<model-key>.jsonl,
32k output limit. Paid with --run; --pair as in run_dock_effort.py (one prompt to both effort levels in turn,
cached).

    uv run python scripts/probe/run_a_effort.py claude-opus-5-5-medium,claude-opus-5-5-high --pair --run
"""

import sys
from pathlib import Path

sys.path.insert(0, "scripts/probe")
from run_dock_effort import run_pair  # noqa: E402

from structure_probe import probe  # noqa: E402

cases = (probe.cases_a({"recent": 22}, 3, fmts=("pdb",))
         + probe.cases_a({}, 3, fmts=("pdb",), rows=list(probe.more_new().itertuples())))
print(f"{len(cases)} cases, {len({c['pdb'] for c in cases})} proteins, {probe.prompt_tokens(cases):,} prompt tokens (o200k)")
if "--run" not in sys.argv:
    raise SystemExit("dry run; pass --run")
if "--pair" in sys.argv:
    run_pair(cases, sys.argv[1].split(","), Path("results/a_effort"), 32000)
else:
    for m in sys.argv[1].split(","):
        probe.run(cases, m, Path(f"results/a_effort/{m}.jsonl"), 32000)
