"""Docking at higher reasoning effort, and a prompt variant at the lowest: PDB in, the rigid move (R, t) out
(pdb_pose, as results/dock_old and results/dock_pose), same complexes, seeds and prompts
-> results/dock_effort/<model-key>.jsonl. Paid with --run.

--sets: old (the 20 famous + 20 obscure of data/dimers_old.tsv), new (the 44 new dimers), or both.
--hints: contact counts (default 1,4). --fmt: pdb_pose, or pdb_pose_hint (one sentence more, dock.HINT_SENTENCE).
--pair: the models (two effort levels of one model) get each prompt one after the other, the prompt marked for
caching, so the second reads it from the cache (Fable through OpenRouter is then kept on Anthropic's own API).

    uv run python scripts/probe/run_dock_effort.py x --sets=old --hints=1                          # dry run
    uv run python scripts/probe/run_dock_effort.py gpt-6.2-sol-medium --sets=old --hints=1 --run
    uv run python scripts/probe/run_dock_effort.py claude-fable-5-2 --sets=old --hints=0,1 --fmt=pdb_pose_hint --run
"""

import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, "scripts/probe")
import run_dock  # noqa: E402

from structure_probe import dock, probe  # noqa: E402
from structure_probe.providers import call  # noqa: E402


def arg(name: str, default: str) -> str:
    return next((a.split("=", 1)[1] for a in sys.argv if a.startswith(f"--{name}=")), default)


def run_pair(cs: list[dict], models: list[str], out_dir: Path, max_tokens: int, workers: int = 8) -> None:
    """As probe.run, one file per model, but each case goes to the models in turn with cache=True."""
    out_dir.mkdir(parents=True, exist_ok=True)
    done = {m: ({r["id"] for r in map(json.loads, (out_dir / f"{m}.jsonl").open()) if "error" not in r}
                if (out_dir / f"{m}.jsonl").exists() else set()) for m in models}
    todo = [c for c in cs if any(c["id"] not in done[m] for m in models)]
    print(f"{models}: {len(todo)} cases to ask", flush=True)
    files = {m: (out_dir / f"{m}.jsonl").open("a") for m in models}
    lock = threading.Lock()

    def one(c):
        meta = {k: v for k, v in c.items() if k != "prompt"}
        for m in models:
            if c["id"] in done[m]:
                continue
            try:
                r = call(m, c["prompt"], max_tokens, cache=True)
                rec = {**meta, "model": m, "text": r.text, "stop": r.stop, "usage": r.usage, **({"detail": r.detail} if r.detail else {})}
            except Exception as e:
                rec = {**meta, "model": m, "error": f"{type(e).__name__}: {e}"[:500]}
            with lock:
                files[m].write(json.dumps(rec, default=str) + "\n")
                files[m].flush()

    with ThreadPoolExecutor(workers) as pool:
        for i, _ in enumerate(pool.map(one, todo), 1):
            if i % 10 == 0 or i == len(todo):
                print(f"{models}: {i}/{len(todo)}", flush=True)


def cases(sets: list[str], hints: list[int], fmt: str) -> list[dict]:
    """run_dock.cases' pdb_pose cases for each set (the same prompts), in fmt."""
    out = []
    for s in sets:
        run_dock.OLD = s == "old"
        for s_, na, a, nb, b, b_true, seed in run_dock.complexes(False):
            given = dock.hints(a, b_true, 4, seed)
            meta = {"pdb": s_.pdb, "kind": s_.kind, "seed": seed, "relatives": int(s_.relatives_a > 0) + int(s_.relatives_b > 0),
                    "tier": s_.tier if s == "old" else "new"}
            text = dock.WRITE["pdb"]([("A", na, a), ("B", nb, b)])
            for n in hints:
                out.append({"id": f"{s_.pdb}:{fmt}:h{n}", **meta, "fmt": fmt, "level": 2 if n else 3, "hints": given[:n],
                            "hints_n": n, "prompt": dock.prompt(text, fmt, 2 if n else 3, given[:n])})
    return out


if __name__ == "__main__":
    sets = arg("sets", "old,new").split(",")
    hints = [int(v) for v in arg("hints", "1,4").split(",")]
    fmt = arg("fmt", "pdb_pose")
    tiers = arg("tiers", "")  # e.g. famous,obscure: only these tiers of the old set
    cs = cases(sets, hints, fmt)
    if tiers:
        cs = [c for c in cs if c["tier"] in tiers.split(",")]
    print(f"{len(cs)} prompts, {len({c['pdb'] for c in cs})} complexes, {probe.prompt_tokens(cs):,} prompt tokens (o200k)")
    if "--run" not in sys.argv:
        raise SystemExit("dry run; pass --run")
    if "--pair" in sys.argv:
        run_pair(cs, sys.argv[1].split(","), Path("results/dock_effort"), 32000, int(arg("workers", "8")))
        raise SystemExit
    for m in sys.argv[1].split(","):
        probe.run(cs, m, Path(f"results/dock_effort/{m}.jsonl"), 32000)
