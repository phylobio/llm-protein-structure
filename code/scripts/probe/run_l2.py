"""Layer 2: answer questions about a given structure -> results/l2/<model>.jsonl. Paid with --run.

Pairs from data/conformer_pairs.tsv (scripts/data/04_conformer_pairs.py); each pair gets one
question set, asked of both conformations in every representation (structure_probe.layer2).

    uv run python scripts/probe/run_l2.py x                         # counts and prompt tokens
    uv run python scripts/probe/run_l2.py claude-opus-5-5 --pilot --run
    uv run python scripts/probe/run_l2.py claude-opus-5-5 --b --pilot --run   # part B: no calculation
"""

import json
import sys
import zlib
from pathlib import Path

import pandas as pd

from structure_probe import layer2, probe
from structure_probe.rcsb import FILES, download

N_PILOT, N_FULL = 5, 60


def cases(limit: int | None = None, part: str = "a") -> list[dict]:
    """part "a": 10 questions, working allowed; part "b": 26 questions, answered without calculating."""
    pairs = pd.read_csv("data/conformer_pairs.tsv", sep="\t")
    out = []
    for p in pairs.itertuples():
        if limit and len({c["pair"] for c in out}) >= limit:
            break
        ea, eb = p.a.split("_")[0], p.b.split("_")[0]
        if not (download(ea) and download(eb)):
            continue
        seed = zlib.crc32(f"{p.a}|{p.b}".encode())
        a, b = layer2.pair(str(FILES / f"{ea}.cif"), p.a, str(FILES / f"{eb}.cif"), p.b, seed)
        if len(a.num) > 250:
            continue
        qs = layer2.questions(a, b, seed) if part == "a" else layer2.questions_b(a, b, seed)
        if qs is None:
            continue
        for conf_name, conf in (("a", a), ("b", b)):
            for fmt in layer2.FORMATS:
                out.append({"id": f"{p.a}|{p.b}:{conf_name}:{fmt}", "pair": f"{p.a}|{p.b}", "conf": conf_name, "fmt": fmt,
                            "questions": qs, "truth": layer2.answers(conf, qs, fmt), "num": conf.num,
                            "prompt": layer2.prompt(conf, qs, fmt, calculate=part == "a")})
    return out


if __name__ == "__main__":
    pilot = "--pilot" in sys.argv
    part = "b" if "--b" in sys.argv else "a"
    cs = cases(N_PILOT if pilot else N_FULL, part)
    print(f"{len(cs)} prompts, {len({c['pair'] for c in cs})} pairs, {probe.prompt_tokens(cs):,} prompt tokens (o200k)")
    if "--run" not in sys.argv:
        raise SystemExit("dry run; pass --run")
    for m in sys.argv[1].split(","):
        probe.run(cs, m, Path(f"results/l2{'_b' if part == 'b' else ''}{'_pilot' if pilot else ''}/{m}.jsonl"), 16000)
