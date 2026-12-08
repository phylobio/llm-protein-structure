"""Edit a structure (rotate a part about a hinge) in five formats -> results/edit[_pilot]/<model>.jsonl.
Paid with --run. Proteins: the new ones of experiment C; --pilot takes the first 8.

    uv run python scripts/probe/run_edit.py claude-opus-5-5,gpt-6.2-sol --pilot --run
"""

import sys
import zlib
from pathlib import Path

import numpy as np

from structure_probe import edit, probe, scene

sys.path.insert(0, "scripts/probe")
from run_c import chains_new  # noqa: E402


def cases(pilot: bool) -> list[dict]:
    out = []
    for cid, _, ch in (chains_new()[:8] if pilot else chains_new()):
        t = edit.task(ch.xyz, zlib.crc32(cid.encode()))
        if len(t["questions"]) < 2:
            continue
        for fmt in scene.FORMATS:
            out.append({"id": f"{cid}:{fmt}", "pdb": cid, "fmt": fmt, "length": len(ch), "first": t["first"],
                        "axis": np.round(t["axis"], 6).tolist(), "questions": [list(map(int, q)) for q in t["questions"]],
                        "prompt": edit.prompt(scene.encode(ch.xyz, ch.names, fmt), fmt, t, len(ch))})
    return out


if __name__ == "__main__":
    pilot = "--pilot" in sys.argv
    cs = cases(pilot)
    print(f"{len(cs)} prompts, {probe.prompt_tokens(cs):,} prompt tokens (o200k)")
    if "--run" not in sys.argv:
        print(cs[2]["prompt"][:1500])
        raise SystemExit("dry run; pass --run")
    for m in sys.argv[1].split(","):
        probe.run(cs, m, Path(f"results/edit{'_pilot' if pilot else ''}/{m}.jsonl"), 48000)
