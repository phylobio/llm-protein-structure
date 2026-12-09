"""rerun_dock_max.py for the open-weight docking runs (run_dock_open.py): every reply whose latest record is cut, in
results/dock (pdb, scene_bb) and results/dock_pose (pdb_pose), asked once more at the route's largest output limit;
a second cut stands as a failure. Paid with --run.

    uv run python scripts/probe/rerun_dock_open_max.py deepseek-v4p1-flash,qwen3p8-2p4t-a95b --run
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import rerun_dock_max as R  # noqa: E402

# Fireworks accepted max_tokens=262144 for each of these on 2026-12-09 (a probe call at that limit)
R.LIMIT.update({m: 262144 for m in ("deepseek-v4p1-flash", "qwen3p8-2p4t-a95b", "minimax-m3", "kimi-k3p1-pro", "nemotron-3-ultra-nvfp4")})
R.SETS.clear()
R.SETS.update({"dock": (False, ("pdb", "scene_bb")), "dock_pose": (False, ("pdb_pose",))})

if __name__ == "__main__":
    import json
    from concurrent.futures import ThreadPoolExecutor
    jobs = [(m, p, c) for m in sys.argv[1].split(",") for p, c in R.todo(m)]
    for m in sys.argv[1].split(","):
        print(m, {d: sum(1 for mm, p, _ in jobs if mm == m and p.parent.name == d) for d in R.SETS}, flush=True)
    if "--run" not in sys.argv:
        raise SystemExit("dry run; pass --run")
    with ThreadPoolExecutor(32) as pool:
        for i, (path, rec) in enumerate(pool.map(lambda j: R.one(*j), jobs), 1):
            with path.open("a") as f:
                f.write(json.dumps(rec, default=str) + "\n")
            print(f"{i}/{len(jobs)} {rec['model']} {rec['id']} {rec.get('stop') or rec.get('error', '')[:80]}", flush=True)
