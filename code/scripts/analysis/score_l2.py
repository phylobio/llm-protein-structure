"""Score layer 2 -> results/<dir>/scored.tsv (one row per question) and a printed summary. Free.

Correct: the amino acid letter; a coordinate within 0.5 A; phi within 5 deg; the segment label;
a distance within 2 A; a triplet's residue number; for "nearest", one of the three nearest
residues; for the count within 10 A, within 20% (at least 1). Pair score: a flip (or stable) question
right in both conformations (chance 25% for flips answered at random).

    uv run python scripts/analysis/score_l2.py results/l2_pilot
"""

import json
import sys
from pathlib import Path

import pandas as pd

from structure_probe import layer2


def correct(kind: str, fmt: str, got, truth) -> bool:
    if got is None:
        return False
    try:
        if kind == "readout_aa" or (kind == "readout_format" and fmt in ("seq",)):
            return str(got).strip().upper()[:1] == truth
        if kind == "readout_format" and fmt.startswith("layered"):
            return str(got).strip().upper() == truth
        if kind == "readout_format":
            return abs(float(got) - truth) <= (0.5 if fmt == "pdb" else 5.0)
        if kind == "distance":
            return abs(float(got) - truth) <= 2.0
        if kind == "nearest":  # among the three nearest
            return int(float(str(got).strip())) in truth
        if kind == "count10":  # within 20% (at least 1)
            return abs(int(float(got)) - truth) <= max(1, round(0.2 * truth))
        return int(float(str(got).strip())) == truth
    except (TypeError, ValueError):
        return False


if __name__ == "__main__":
    d = Path(sys.argv[1])
    rows = []
    for p in sorted(d.glob("*.jsonl")):
        for r in map(json.loads, p.open()):
            if "error" in r:
                continue
            got = layer2.parse(r["text"], len(r["questions"]))
            for k, (q, g, t) in enumerate(zip(r["questions"], got, r["truth"])):
                err = None
                if q["kind"] == "distance":
                    try:
                        err = abs(float(g) - t)
                    except (TypeError, ValueError):
                        pass
                rows.append({"model": r["model"], "pair": r["pair"], "conf": r["conf"], "fmt": r["fmt"], "q": k,
                             "kind": q["kind"], "answered": g is not None, "correct": correct(q["kind"], r["fmt"], g, t),
                             "dist_err": err, "stop": r["stop"],
                             "out_tokens": (r.get("usage") or {}).get("output_tokens") or (r.get("usage") or {}).get("completion_tokens")})
    df = pd.DataFrame(rows)
    df.to_csv(d / "scored.tsv", sep="\t", index=False)
    pd.set_option("display.width", 200)
    print(df.pivot_table(index=["model", "fmt"], columns="kind", values="correct", aggfunc="mean").round(2).to_string())
    pair = (df[df.kind.isin(["flip", "stable"])].groupby(["model", "fmt", "kind", "pair", "q"]).correct.all()
            .groupby(["model", "fmt", "kind"]).mean().unstack().round(2))
    print("\nboth conformations right:\n" + pair.to_string())
