"""Data for blog/figs/task_chain.html: what experiment C asks (the whole chain), on the protein of the chain figure. Free.

PDB 9TVB (new, no known relative; the 3D example in blog/figs/chain.html), given the sequence, Fable 5.2.
- The chain is the rotated one of scripts/probe/run_c.py (chains_new); each call's prompt is rebuilt with
  structure_probe.rollout.prompt from the model's own earlier residues, exactly as rollout.rollout does
  (results/c_new stores the replies, not the prompts). Only the first prompt is shown in full here.
- The replies are Fable's in results/c_new/claude-fable-5-2.jsonl (data, never executed): 3 calls.
- lDDT from results/c_new/scored.tsv (score_c.py), recomputed here with rollout.lddt_ca; ESMFold's from
  results/c_new/esmfold.tsv.

    uv run python blog/build/task_chain.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, "scripts/probe")
from run_c import chains_new  # noqa: E402
from task_common import plane, write  # noqa: E402

from structure_probe import formats, rollout  # noqa: E402
from structure_probe.structure import Chain  # noqa: E402

MODEL, NAME, PDB = "claude-fable-5-2", "Fable 5.2", "9TVB"
K = rollout.K_C

ch = {cid: c for cid, _, c in chains_new()}[PDB]
L = len(ch)
ctx = Chain(ch.pdb, ch.chain, list(ch.names[:K]), ch.xyz[:K].copy(), np.zeros((K, 4)))
prompt = rollout.prompt(formats.write(ctx, K, "pdb"), K, min(K + rollout.CHUNK, L), ch.seq)
instr, context = prompt.split("\n\n", 1)
lines = context.splitlines()
assert lines[-1].split()[2:6] == ["C", ch.names[K - 1], "A", str(K)], lines[-1]

rec = next(r for r in map(json.loads, open(f"results/c_new/{MODEL}.jsonl")) if r["pdb"] == PDB and r["seq"])
calls = rec["calls"]
texts = [[ln.rstrip() for ln in c["text"].strip().splitlines()] for c in calls]
assert all(ln.startswith("ATOM") for t in texts for ln in t), "replies are bare ATOM lines"
spans = [(c["k"] + 1, c["end"]) for c in calls]

# what it wrote, as rollout.rollout parsed it, and the score
pred = np.array(rec["pred"]).reshape(-1, 3, 3)[:, 1]
assert len(pred) == L - K
whole = np.concatenate([ch.xyz[:K, 1], pred])
true = ch.xyz[:, 1]
lddt = rollout.lddt_ca(whole, true, K)
sc = pd.read_csv("results/c_new/scored.tsv", sep="\t")
row = sc[(sc.model == MODEL) & (sc.pdb == PDB) & (sc.seq == True)].iloc[0]  # noqa: E712
assert abs(row.lddt - lddt) < 1e-6
esm = float(pd.read_csv("results/c_new/esmfold.tsv", sep="\t").set_index("pdb").loc[PDB, "lddt"])


proj = plane(np.concatenate([true, whole[K:]]), along=whole[-1] - true[0])
proj3 = plane(np.concatenate([true, whole[K:]]), along=whole[-1] - true[0], dims=3)
r1 = lambda xs: [[round(v, 1) for v in proj3(x)] for x in xs]  # noqa: E731
# backbones for the cartoons: the truth, and the chain as the model built it (its own atoms, parsed as
# rollout.rollout parses them; an O it did not write placed by rollout.place_o, as rollout does)
bb, prev_o = [], None
for c in calls:
    new = rollout.parse_residues(c["text"], K + len(bb))
    if not bb:
        prev_o = next((np.array([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])]) for ln in c["text"].splitlines()
                       if ln.startswith("ATOM") and ln[12:16].strip() == "O" and int(ln[22:26]) == K), None)
    bb += [a for _, a in new][: L - K - len(bb)]
assert len(bb) == L - K and np.allclose([x["CA"] for x in bb], pred, atol=1e-3)
model_bb = [r.copy() for r in ch.xyz[:K]]
if prev_o is not None:
    model_bb[-1][3] = prev_o
for i, x in enumerate(bb):
    o = x.get("O")
    if o is None:
        o = rollout.place_o(np.array(x["CA"]), np.array(x["C"]), np.array(bb[i + 1]["N"])) if i + 1 < len(bb) else np.array(x["C"])
    model_bb.append(np.array([x["N"], x["CA"], x["C"], o], float))
r2 = lambda xs: [[[round(v, 2) for v in proj3(p_)] for p_ in res] for res in xs]  # noqa: E731
data = {
    "kind": "chain",
    "ask": "Continue the structure to the end of the chain.",
    "steps": [
        {"label": "Given", "sub": f"the first {K} amino acids, and the full sequence"},
        {"label": f"{NAME} writes", "sub": f"the remaining {L - K}, {rollout.CHUNK} at a time, each from its own earlier output"},
        {"label": "Scored", "sub": "lDDT: how many short distances are kept"},
    ],
    "given": K, "seq": ch.seq, "model": NAME, "score": f"{lddt:.2f}", "ref": f"{esm:.2f}",
    "truth": [proj(x) for x in true], "model_xy": [proj(x) for x in whole], "truth3": r1(true), "model3": r1(whole), "truthBB": r2(ch.xyz), "modelBB": r2(model_bb),
}
data["model"], data["modelName"] = data.pop("model_xy"), NAME
cap = f"PDB {PDB} ({L} amino acids), new, with no known relative: backbone cartoons, in the frame the model saw."
write("task_chain", "fable", data, cap)
print(json.dumps({"L": L, "given_lines": len(lines), "calls": [(a, b, len(t)) for t, (a, b) in zip(texts, spans)],
                  "lddt": round(lddt, 3), "esmfold": round(esm, 3)}, indent=1))
