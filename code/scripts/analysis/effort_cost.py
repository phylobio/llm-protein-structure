"""Spend so far, and a projection, for the effort sweep and the prompt-hint condition. Free.

Spend: OpenRouter's reported cost (Fable); tokens x list price otherwise (Opus 5.5 $4/$20 per million
input/output, cache reads $0.20; GPT-6.2 Sol assumed $2/$10, cached input $0.20, not checked).
Projection: mean input tokens of the low-effort replies to the same prompts (results/dock_old, dock_pose,
results/a), output tokens x a factor per effort (measured from the replies so far once there are some).

    uv run python scripts/analysis/effort_cost.py
"""

import json
from pathlib import Path

PRICE = {"claude-opus-5-5": (4, 20, 0.2), "gpt-6.2-sol": (2, 10, 0.2), "claude-fable-5-2": (8, 40, 0.8)}


def base(model: str) -> str:
    return next(k for k in PRICE if model.startswith(k))


def cost(r: dict) -> float:
    u = r.get("usage") or {}
    if u.get("cost") is not None:
        return float(u["cost"])
    pi, po, pc = PRICE[base(r["model"])]
    out = u.get("output_tokens") or u.get("completion_tokens") or 0
    if "cache_creation_input_tokens" in u:  # Anthropic: input_tokens excludes cache writes (1.25x) and reads (0.1x)
        inp = (u.get("input_tokens") or 0) + 1.25 * (u.get("cache_creation_input_tokens") or 0)
        return (inp * pi + (u.get("cache_read_input_tokens") or 0) * pc + out * po) / 1e6
    inp = u.get("input_tokens") or 0
    cached = (u.get("input_tokens_details") or {}).get("cached_tokens") or 0
    return ((inp - cached) * pi + cached * pc + out * po) / 1e6


def spend(dirs=("results/dock_effort", "results/dock_effort_64k", "results/dock_effort_maxout", "results/a_effort")) -> dict:
    tot = {}
    for d in dirs:
        for p in Path(d).glob("*.jsonl"):
            for r in map(json.loads, p.open()):
                if "usage" in r:
                    key = (d.split("/")[-1], r["model"], r.get("fmt"))
                    tot[key] = tot.get(key, 0) + cost(r)
    return tot


if __name__ == "__main__":
    s = spend()
    for k, v in sorted(s.items()):
        print(f"{k[0]:12s} {k[1]:28s} {str(k[2]):14s} ${v:7.2f}")
    print(f"total ${sum(s.values()):.2f}")
