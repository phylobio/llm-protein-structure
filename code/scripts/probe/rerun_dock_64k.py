"""Rerun once, with a 64k output limit, the Fable-high docking replies cut at 32k (stop "length") in
results/dock_effort -> results/dock_effort_64k/<model>.jsonl; same prompt, kept on Anthropic's API as the
first call was (cache=True). A second cut stands as a failure. Paid with --run.

    uv run python scripts/probe/rerun_dock_64k.py claude-fable-5-2-high --run
"""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, "scripts/probe")
from run_dock_effort import cases  # noqa: E402

from structure_probe.providers import call  # noqa: E402

LIMIT = 64000
m = sys.argv[1]
first = {}
for r in map(json.loads, open(f"results/dock_effort/{m}.jsonl")):
    if "error" not in r:
        first[r["id"]] = r
cut = {i for i, r in first.items() if r.get("stop") in ("length", "max_tokens") and r["fmt"] == "pdb_pose"}
out = Path(f"results/dock_effort_64k/{m}.jsonl")
out.parent.mkdir(exist_ok=True)
done = {json.loads(ln)["id"] for ln in out.open() if "error" not in json.loads(ln)} if out.exists() else set()
todo = [c for c in cases(["old", "new"], [1, 4], "pdb_pose") if c["id"] in cut and c["id"] not in done]
print(f"{m}: {len(cut)} cut at 32k, {len(todo)} to rerun", flush=True)
if "--run" not in sys.argv:
    raise SystemExit("dry run; pass --run")


def one(c):
    meta = {k: v for k, v in c.items() if k != "prompt"}
    try:
        r = call(m, c["prompt"], LIMIT, cache=True)
        return {**meta, "model": m, "text": r.text, "stop": r.stop, "usage": r.usage, "max_tokens": LIMIT,
                **({"detail": r.detail} if r.detail else {})}
    except Exception as e:
        return {**meta, "model": m, "error": f"{type(e).__name__}: {e}"[:500]}


with ThreadPoolExecutor(8) as pool, out.open("a") as f:
    for i, rec in enumerate(pool.map(one, todo), 1):
        f.write(json.dumps(rec, default=str) + "\n")
        f.flush()
        print(f"{m}: {i}/{len(todo)}", flush=True)
