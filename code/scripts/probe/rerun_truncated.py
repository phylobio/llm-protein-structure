"""Rerun experiment A replies that hit the output limit with no readable answer, once, with a
32k limit; the new reply replaces the truncated record in results/<dir>/<model>.jsonl. A second
truncation stays as it is and counts as a failure (unparsed). Paid with --run.

A reply qualifies when its stop reason is the output limit (length / max_tokens) and score.py
reads no residue from it. The prompt is rebuilt exactly as run.py built it (case id -> prompt).

    uv run python scripts/probe/rerun_truncated.py results/a            # counts only
    uv run python scripts/probe/rerun_truncated.py results/a --run
    uv run python scripts/probe/rerun_truncated.py results/a_orig --run
"""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from structure_probe import probe
from structure_probe.providers import call

sys.path.insert(0, "scripts/analysis")
from score import score_a  # noqa: E402

LIMIT_STOPS, MAX_TOKENS = ("length", "max_tokens"), 32000
PER_TIER = {"famous": 9, "old": 40, "recent": 22}  # as run.py


def truncated(r: dict) -> bool:
    """Truncated and unreadable, and not already the 32k rerun (a second truncation stands)."""
    return ("error" not in r and r.get("stop") in LIMIT_STOPS and r.get("max_tokens", 0) < MAX_TOKENS
            and not bool(score_a([r]).parsed.iloc[0]))


def prompts(d: Path) -> dict:
    if d.name == "a_orig":
        cases = probe.cases_a(PER_TIER, 3, "orig", ("pdb",))
    else:
        cases = probe.cases_a(PER_TIER, 3) + probe.cases_a({}, 3, fmts=("pdb", "cif", "table", "angles"),
                                                           rows=list(probe.more_new().itertuples()))
    return {c["id"]: c["prompt"] for c in cases}


if __name__ == "__main__":
    d = Path(sys.argv[1])
    ask = prompts(d)
    for p in sorted(d.glob("*.jsonl")):
        recs = [json.loads(ln) for ln in p.open()]
        todo = [r for r in recs if truncated(r)]
        if not todo:
            continue
        print(f"{p}: {len(todo)} truncated", flush=True)
        if "--run" not in sys.argv:
            continue
        side = Path(f"/tmp/lsp/rerun_{d.name}_{p.stem}.jsonl")  # new replies as they arrive, so a crash loses nothing
        have = {json.loads(ln)["id"]: json.loads(ln) for ln in side.open()} if side.exists() else {}
        have = {k: v for k, v in have.items() if "error" not in v}
        need = [r for r in todo if r["id"] not in have]

        def one(r):
            meta = {k: v for k, v in r.items() if k not in ("text", "stop", "usage")}
            try:
                x = call(r["model"], ask[r["id"]], MAX_TOKENS)
            except Exception as e:
                return {**meta, "error": f"{type(e).__name__}: {e}"[:500]}
            return {**meta, "text": x.text, "stop": x.stop, "usage": x.usage, "max_tokens": MAX_TOKENS,
                    "first_stop": r["stop"], "first_usage": r["usage"]}

        with ThreadPoolExecutor(8) as pool, side.open("a") as f:
            for i, rec in enumerate(pool.map(one, need), 1):
                f.write(json.dumps(rec, default=str) + "\n")
                f.flush()
                if "error" not in rec:
                    have[rec["id"]] = rec
                if i % 10 == 0 or i == len(need):
                    print(f"{p.stem}: {i}/{len(need)}", flush=True)
        out = [have[r["id"]] if truncated(r) and r["id"] in have else r for r in recs]
        p.write_text("".join(json.dumps(r, default=str) + "\n" for r in out))
        print(f"{p}: replaced {sum(a is not b for a, b in zip(out, recs))}", flush=True)
