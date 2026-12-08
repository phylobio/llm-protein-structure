"""Rerun once, at the model's maximum output limit, every docking reply whose latest record is truncated
(stop length / max_tokens / max_output_tokens) in results/dock and results/dock_old; same prompt. The rerun
is appended to the same jsonl (with max_tokens), so the latest record per case is the one scored; a second
cut stands as a failure. Paid with --run.

    uv run python scripts/probe/rerun_dock_max.py claude-fable-5-2,claude-opus-5-5,muse-spark-1.3 --run
"""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, "scripts/probe")
import run_dock  # noqa: E402

from structure_probe.providers import call  # noqa: E402

# largest max_tokens each route accepts (2026-12-05): Anthropic's 400 names 128000 for Opus 5.5; OpenRouter
# lists 128000 for Fable 5.2 and 943718 for Muse Spark 1.3 (a probe call at each limit was accepted)
LIMIT = {"claude-opus-5-5": 128000, "claude-fable-5-2": 128000, "muse-spark-1.3": 943718, "gpt-6.2-sol": 128000}
CUT = ("length", "max_tokens", "max_output_tokens", "incomplete")
SETS = {"dock": (False, ("pdb", "scene", "usd_tree", "blender", "scene_bb")), "dock_old": (True, ("pdb", "scene", "pdb_pose", "scene_pose"))}


def latest(path: Path) -> dict:
    out = {}
    for r in map(json.loads, path.open()):
        if "error" not in r:
            out[r["id"]] = r
    return out


def todo(m: str) -> list[tuple[Path, dict]]:
    out = []
    for d, (old, fmts) in SETS.items():
        path = Path(f"results/{d}/{m}.jsonl")
        cut = {i for i, r in latest(path).items() if r.get("stop") in CUT and not r.get("max_tokens")}
        run_dock.OLD, run_dock.FORMATS = old, fmts
        out += [(path, c) for c in run_dock.cases(False) if c["id"] in cut]
    return out


def one(m, path, c):
    meta = {k: v for k, v in c.items() if k != "prompt"}
    try:
        r = call(m, c["prompt"], LIMIT[m])
        return path, {**meta, "model": m, "text": r.text, "stop": r.stop, "usage": r.usage, "max_tokens": LIMIT[m],
                      **({"detail": r.detail} if r.detail else {})}
    except Exception as e:
        return path, {**meta, "model": m, "error": f"{type(e).__name__}: {e}"[:500], "max_tokens": LIMIT[m]}


if __name__ == "__main__":
    jobs = [(m, p, c) for m in sys.argv[1].split(",") for p, c in todo(m)]
    for m in sys.argv[1].split(","):
        print(m, {d: sum(1 for mm, p, _ in jobs if mm == m and p.parent.name == d) for d in SETS}, flush=True)
    if "--run" not in sys.argv:
        raise SystemExit("dry run; pass --run")
    with ThreadPoolExecutor(max(1, len(jobs))) as pool:
        for i, (path, rec) in enumerate(pool.map(lambda j: one(*j), jobs), 1):
            with path.open("a") as f:
                f.write(json.dumps(rec, default=str) + "\n")
            print(f"{i}/{len(jobs)} {rec['model']} {rec['id']} {rec.get('stop') or rec.get('error', '')[:80]}", flush=True)
