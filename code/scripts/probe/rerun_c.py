"""Rerun, from scratch, experiment C rollouts that ended early for a reason other than the model:
- a chunk that rollout.parse_residues now reads (records with shifted columns, read by their fields)
  but the earlier fixed-column parser read as nothing, ending the rollout: same limit (16k);
- a last chunk that hit the output limit and added nothing: once more with a 32k limit (a second
  truncation stands and counts as a failure).
The old record is removed from results/<dir>/<model>.jsonl and the rollout run again. Paid with --run.

    uv run python scripts/probe/rerun_c.py results/c_new          # list only
    uv run python scripts/probe/rerun_c.py results/c_new --run
"""

import json
import sys
from pathlib import Path

from structure_probe import rollout

sys.path.insert(0, "scripts/probe")
from run_c import chains, chains_new  # noqa: E402

LIMIT_STOPS = ("length", "max_tokens")


def reason(r: dict) -> str | None:
    calls = r["calls"]
    for c in calls:
        if "text" in c and c["added"] == 0 and rollout.parse_residues(c["text"], c["k"]):
            return "parse"
    last = calls[-1] if calls else {}
    if last.get("stop") in LIMIT_STOPS and last.get("added") == 0 and r.get("max_tokens", 16000) < 32000:
        return "limit"
    return None


if __name__ == "__main__":
    d = Path(sys.argv[1])
    items = {cid: (cid, tier, ch) for cid, tier, ch in (chains_new() if d.name == "c_new" else chains())}
    for p in sorted(d.glob("*.jsonl")):
        recs = [json.loads(ln) for ln in p.open()]
        redo = {r["id"]: reason(r) for r in recs if reason(r)}
        if not redo:
            continue
        print(p, redo, flush=True)
        if "--run" not in sys.argv:
            continue
        p.write_text("".join(json.dumps(r, default=str) + "\n" for r in recs if r["id"] not in redo))
        for why, max_tokens in (("parse", 16000), ("limit", 32000)):
            ids = [i for i, w in redo.items() if w == why]
            for seq in (True, False):
                pdbs = [i.split(":")[0] for i in ids if i.endswith(":seq" if seq else ":noseq")]
                if pdbs:
                    rollout.run([items[x] for x in pdbs], p.stem, p, conds=(seq,), max_tokens=max_tokens)
