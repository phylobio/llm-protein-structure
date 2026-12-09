"""Docking for the open-weight models, the conditions the post compares, on the 44 new dimers: four contacts with
chain B rewritten in PDB and in the scene format
with the PDB's backbone atoms (scene_bb, as in the post's docking figure) (-> results/dock/<model>.jsonl), and the rigid move (R, t) from the
PDB input with no contacts and with four (-> results/dock_pose/<model>.jsonl). The same cases, ids and prompts as
run_dock.py, so score_dock.py scores them as it does every other model. Paid with --run.

    uv run python scripts/probe/run_dock_open.py deepseek-v4p1-flash,qwen3p8-2p4t-a95b --run
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import run_dock  # noqa: E402
from structure_probe import probe  # noqa: E402


def pick(formats, hints) -> list[dict]:
    run_dock.FORMATS, run_dock.HINTS = formats, hints
    return [c for c in run_dock.cases(False) if c["hints_n"] is not None]  # no interface question


rewrite, pose = pick(("pdb", "scene_bb"), (4,)), pick(("pdb_pose",), (0, 4))
print(f"rewrite {len(rewrite)}, pose {len(pose)} prompts; {probe.prompt_tokens(rewrite + pose):,} prompt tokens (o200k)")
if "--run" not in sys.argv:
    raise SystemExit("dry run; pass --run")
for m in sys.argv[1].split(","):
    probe.run(rewrite, m, Path(f"results/dock/{m}.jsonl"), 32000, 8)
    probe.run(pose, m, Path(f"results/dock_pose/{m}.jsonl"), 32000, 8)
