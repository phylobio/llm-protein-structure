"""Rerun once, at the model's maximum output limit, every docking reply in results/dock_effort that is still
cut at its limit (its last attempt: the as-run reply, or the 64k rerun in results/dock_effort_64k)
-> results/dock_effort_maxout/<model>.jsonl. Same prompt; cache=True as the effort runs (Fable kept on
Anthropic's API). Still cut at the maximum = failure. Paid with --run.

Maximum output: Opus 5.5 128,000 (the API's 400 names it); Fable 5.2 on OpenRouter 128,000 (its listed
max_completion_tokens); GPT-6.2 Sol: the Responses API accepted every value tried up to 1,000,000 without
error, so 1,000,000 (the model's own cap applies).

    uv run python scripts/probe/rerun_dock_effort_max.py            # counts
    uv run python scripts/probe/rerun_dock_effort_max.py --run
"""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, "scripts/probe")
from run_dock_effort import cases  # noqa: E402

from structure_probe.providers import call  # noqa: E402

MAX = {"claude-opus-5-5": 128000, "claude-fable-5-2": 128000, "gpt-6.2-sol": 1000000}
CUT = ("length", "max_tokens", "max_output_tokens")


def limit(model: str) -> int:
    return next(v for k, v in MAX.items() if model.startswith(k))


def last_attempts() -> dict:
    """(model, id) -> the last successful attempt, as-run first, then the 64k rerun."""
    last = {}
    for d in ("results/dock_effort", "results/dock_effort_64k"):
        for p in Path(d).glob("*.jsonl"):
            for r in map(json.loads, p.open()):
                if "error" not in r:
                    last[(r["model"], r["id"])] = r
    return last


if __name__ == "__main__":
    out_dir = Path("results/dock_effort_maxout")
    out_dir.mkdir(exist_ok=True)
    done = set()
    for p in out_dir.glob("*.jsonl"):
        done |= {(r["model"], r["id"]) for r in map(json.loads, p.open()) if "error" not in r}
    cut = [k for k, r in last_attempts().items() if r.get("stop") in CUT and k not in done]
    prompts = {c["id"]: c for fmt in ("pdb_pose", "pdb_pose_hint") for c in cases(["old", "new"], [0, 1, 4], fmt)}
    for m in sorted({m for m, _ in cut}):
        print(f"{m}: {sum(1 for x, _ in cut if x == m)} still cut, rerun at {limit(m):,}")
    if "--run" not in sys.argv:
        raise SystemExit("dry run; pass --run")
    files = {}

    def one(k):
        m, i = k
        c = prompts[i]
        meta = {kk: v for kk, v in c.items() if kk != "prompt"}
        try:
            r = call(m, c["prompt"], limit(m), cache=True)
            return {**meta, "model": m, "text": r.text, "stop": r.stop, "usage": r.usage, "max_tokens": limit(m),
                    **({"detail": r.detail} if r.detail else {})}
        except Exception as e:
            return {**meta, "model": m, "error": f"{type(e).__name__}: {e}"[:500]}

    with ThreadPoolExecutor(32) as pool:
        for n, rec in enumerate(pool.map(one, cut), 1):
            f = files.setdefault(rec["model"], (out_dir / f"{rec['model']}.jsonl").open("a"))
            f.write(json.dumps(rec, default=str) + "\n")
            f.flush()
            print(f"{n}/{len(cut)} {rec['model']} {rec['id']} {rec.get('stop', rec.get('error', ''))[:80]}", flush=True)
