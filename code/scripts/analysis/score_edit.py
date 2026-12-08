"""Score the edit replies -> results/<dir>/scored.tsv and a printed summary. Free.

Per reply, from the C-alphas decoded in the frame the model saw:
- moved_rmsd: RMSD of the moved part against the rotated truth (no superposition: the edit is in place);
- fixed_rmsd: RMSD of the rest against where it was;
- hinge: the C-alpha step across the hinge (3.8 A when the chain stays joined);
- complete: every residue written; q_right: the two consequence questions answered right.
Reference: leaving the part unmoved gives moved_rmsd = the RMSD the edit causes.

    uv run python scripts/analysis/score_edit.py results/edit_pilot
"""

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from structure_probe import edit, scene

sys.path.insert(0, "scripts/probe")
from run_c import chains_new  # noqa: E402

if __name__ == "__main__":
    d = Path(sys.argv[1])
    truth = {cid: ch for cid, _, ch in chains_new()}
    rows = []
    for p in sorted(d.glob("*.jsonl")):
        for r in map(json.loads, p.open()):
            if "error" in r:
                continue
            ch, first = truth[r["pdb"]], r["first"]
            ca = ch.xyz[:, 1]
            R = edit.rotation(np.array(r["axis"]), edit.ANGLE)
            target = ca.copy()
            target[first:] = (ca[first:] - ca[first]) @ R.T + ca[first]
            body = re.sub(r"^.*ANSWERS:.*$", "", r["text"], flags=re.M)  # the answer line is not part of the structure
            got = scene.decode(body, r["fmt"])
            L = len(ca)
            P = np.array([got.get(i + 1, np.full(3, np.nan)) for i in range(L)])
            ok = ~np.isnan(P).any(1)
            mv, fx = ok[first:], ok[:first]
            ans = re.search(r"ANSWERS:\s*q1\s*=\s*(\d+)\s*,\s*q2\s*=\s*(\d+)", r["text"])
            right = [int(ans.group(k + 1)) == q[3] + 1 for k, q in enumerate(r["questions"])] if ans else [False, False]
            rows.append({
                "model": r["model"], "pdb": r["pdb"], "fmt": r["fmt"], "complete": bool(ok.all()),
                "moved_rmsd": float(np.sqrt(((P[first:][mv] - target[first:][mv]) ** 2).sum(1).mean())) if mv.any() else np.nan,
                "unmoved_rmsd": float(np.sqrt(((ca[first:] - target[first:]) ** 2).sum(1).mean())),
                "fixed_rmsd": float(np.sqrt(((P[:first][fx] - ca[:first][fx]) ** 2).sum(1).mean())) if fx.any() else np.nan,
                "hinge": float(np.linalg.norm(P[first] - P[first - 1])) if ok[first] and ok[first - 1] else np.nan,
                "q_right": float(np.mean(right)),
                "out_tokens": (r.get("usage") or {}).get("output_tokens") or (r.get("usage") or {}).get("completion_tokens")})
    df = pd.DataFrame(rows)
    df.to_csv(d / "scored.tsv", sep="\t", index=False)
    pd.set_option("display.width", 200)
    df["moved_ok"] = df.moved_rmsd < 1.0
    print(df.groupby(["model", "fmt"]).agg(n=("pdb", "size"), complete=("complete", "mean"), moved_ok=("moved_ok", "mean"),
                                           moved_rmsd=("moved_rmsd", "median"), unmoved=("unmoved_rmsd", "median"),
                                           fixed_rmsd=("fixed_rmsd", "median"), hinge=("hinge", "median"),
                                           q_right=("q_right", "mean"), tokens=("out_tokens", "mean")).round(2).to_string())
