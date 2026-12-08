"""Score fold-from-sequence replies -> results/<dir>/scored.tsv and a printed summary. Free.

Per reply: residues written (of the chain), C-alpha lDDT over the whole chain (superposition-free;
unwritten residues score 0), TM-score (superposed; unwritten residues add 0), the share of C-alpha
neighbours closer than 2.8 A or farther than 4.5 A along the chain (broken chain geometry), and,
for the scene formats, the share of residues whose element type (H/E/L) matches DSSP on the truth.
Baselines on the same proteins: an ideal alpha helix through the whole chain, and a straight strand.

    uv run python scripts/analysis/score_fold.py results/fold_pilot
"""

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from structure_probe import rollout, scene
from structure_probe.structure import extend

sys.path.insert(0, "scripts/probe")
from run_c import chains_new  # noqa: E402


def scores(pred: dict, true_ca: np.ndarray) -> dict:
    L = len(true_ca)
    P = np.array([pred.get(i + 1, np.full(3, np.nan)) for i in range(L)])
    ok = ~np.isnan(P).any(1)
    steps = np.linalg.norm(np.diff(P, axis=0), axis=1)
    steps = steps[~np.isnan(steps)]
    return {"written": int(ok.sum()), "lddt": rollout.lddt_ca(P, true_ca, 0), "tm": rollout.tm_score(P, true_ca),
            "bad_steps": float(((steps < 2.8) | (steps > 4.5)).mean()) if len(steps) else np.nan}


def ideal(n: int, phi: float, psi: float) -> np.ndarray:
    start = np.array([[[0.0, 1.458, 0.0], [0.0, 0.0, 0.0], [1.525, 0.0, 0.0]]])
    return np.concatenate([start, extend(start, [(psi, 180.0, 117.2, 121.7, phi, 111.2)] * (n - 1))])[:, 1]


def ss_match(text: str, fmt: str, true_els: list) -> float:
    """Share of residues whose element type in the reply matches the truth's (scene formats only)."""
    truth = {}
    for s, e, t in true_els:
        for i in range(s, e + 1):
            truth[i + 1] = t
    got = {}
    if fmt == "scene":
        for m in re.finditer(r"^S\d+\s+([HEL])\s+(\d+)\s+(\d+)", text, re.M):
            for i in range(int(m.group(2)), int(m.group(3)) + 1):
                got.setdefault(i, m.group(1))
    else:
        kinds = {"helix": "H", "strand": "E", "loop": "L"}
        pat = (r'element\(\s*"[^"]*"\s*,\s*"(\w+)"\s*,\s*(\d+)\s*,\s*(\d+)' if fmt == "blender"
               else r'kind\s*=\s*"(\w+)"(?:(?!kind\s*=).)*?int\[\]\s*residues\s*=\s*\[\s*(\d+)[^\]]*?(\d+)\s*\]')
        for m in re.finditer(pat, text, re.S):
            for i in range(int(m.group(2)), int(m.group(3)) + 1):
                got.setdefault(i, kinds.get(m.group(1), "L"))
    return float(np.mean([got.get(i) == t for i, t in truth.items()]))


if __name__ == "__main__":
    d = Path(sys.argv[1])
    truth = {cid: ch for cid, _, ch in chains_new()}
    rows = []
    for cid, ch in truth.items():
        for name, ca in (("ideal helix", ideal(len(ch), -57, -47)), ("straight strand", ideal(len(ch), -120, 130))):
            rows.append({"model": name, "pdb": cid, "fmt": "-", **scores({i + 1: p for i, p in enumerate(ca)}, ch.xyz[:, 1])})
    for p in sorted(d.glob("*.jsonl")):
        for r in map(json.loads, p.open()):
            if "error" in r or r["pdb"] not in truth:
                continue
            ch = truth[r["pdb"]]
            pred = scene.decode(r["text"], r["fmt"])
            row = {"model": r["model"], "pdb": r["pdb"], "fmt": r["fmt"], "stop": r["stop"], **scores(pred, ch.xyz[:, 1]),
                   "out_tokens": (r.get("usage") or {}).get("output_tokens") or (r.get("usage") or {}).get("completion_tokens")}
            if r["fmt"] in ("scene", "usd_tree", "blender"):
                row["ss_match"] = ss_match(r["text"], r["fmt"], scene.elements(ch.xyz))
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(d / "scored.tsv", sep="\t", index=False)
    pd.set_option("display.width", 200)
    df = df[df.pdb.isin(set(df[df.fmt != "-"].pdb))]
    print(df.groupby(["model", "fmt"])[["written", "lddt", "tm", "bad_steps", "ss_match", "out_tokens"]].median().round(2).to_string())
