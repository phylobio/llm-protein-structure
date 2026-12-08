"""Data for blog/figs/chain.html: whole chains of new proteins, with and without an earlier relative. Free.

Chart: C-alpha lDDT of the whole chain (score_c.py; given the first 20 residues and the sequence)
on the 41 new proteins of results/c_new, split by whether template_baseline.py found an earlier
relative (template.tsv has a template). Per protein and model, plus copying the relative, ESMFold
(esmfold_ref.py) and the ideal-helix baseline. Medians with a 95% bootstrap interval over
proteins, as in scripts/figures/blog_more.py (blog_chain).

3D: in each group, the protein whose Fable 5.2 lDDT is nearest that group's median (ties: the one
whose ESMFold lDDT is nearest ESMFold's median). Fable's chain is re-parsed from its reply texts
with structure_probe.rollout.parse_residues (data only, never executed) and checked against the
stored prediction; ESMFold's from its cached PDB. Each is superposed on the truth by Kabsch on
the C-alphas of the scored part (residues 21..L; the given N-terminal 20 can be a loose tail). Coordinates: backbone N, CA, C, O, 2 decimals, centred on the truth; 3Dmol assigns secondary
structure from each chain's own backbone, as in rotation.html.

    uv run python blog/build/chain.py
"""

import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from structure_probe import formats, rollout

sys.path.insert(0, "scripts/probe")
from run_c import chains_new  # noqa: E402

FRAG = Path("blog/figs/chain.html")
CACHE = Path("data/cache/esmfold")  # esmfold_ref.py's cache (that module folds on import, so it is not imported)
MODELS = [("claude-fable-5-2", "Fable 5.2", "fable"), ("claude-opus-5-5", "Opus 5.5", "opus55"),
          ("gpt-6.2-sol", "GPT-6.2 Sol", "gpt"), ("gpt-6.2-astra", "GPT-6.2 Astra", "astra"),
          ("gemini-4-carbon-or", "Gemini 4 Carbon", "carbon"),
          ("muse-spark-1.3", "Muse Spark 1.3", "muse")]


def bmed(v: np.ndarray, rng) -> list[float]:
    m = [np.median(rng.choice(v, len(v))) for _ in range(2000)]
    return [round(float(np.median(v)), 3), *[round(float(x), 3) for x in np.percentile(m, [2.5, 97.5])]]


def row(label, key, g, rng):
    g = g.sort_values("pdb")
    return {"label": label, "key": key, "med": bmed(g.lddt.to_numpy(), rng),
            "pts": [[p, round(float(l), 3), round(float(t), 3)] for p, l, t in zip(g.pdb, g.lddt, g.tm)]}


def ca(pdb_text: str) -> np.ndarray:
    """As esmfold_ref.ca: the C-alphas of a PDB text."""
    return np.array([[float(ln[30:38]), float(ln[38:46]), float(ln[46:54])] for ln in pdb_text.splitlines()
                     if ln.startswith("ATOM") and ln[12:16].strip() == "CA"])


def superpose(P: np.ndarray, Q: np.ndarray, fit: slice) -> np.ndarray:
    """P moved onto Q by the Kabsch fit of P[fit] on Q[fit] (as rollout.kabsch, applied to every row)."""
    pc, qc = P[fit].mean(0), Q[fit].mean(0)
    U, _, Vt = np.linalg.svd((P[fit] - pc).T @ (Q[fit] - qc))
    R = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt
    out = (P - pc) @ R + qc
    assert np.allclose(out[fit], rollout.kabsch(P[fit], Q[fit]))
    return out


def fable_backbone_from_text(rec: dict, ch, k: int) -> np.ndarray:
    """Replay rollout.rollout's bookkeeping on the stored reply texts (parsed with rollout.parse_residues,
    never executed): N, CA, C, O of residues 1..k+written, (n, 4, 3). The given residues are the truth;
    a missing O is placed as rollout places it (rollout.place_o), and the O of the residue a call
    continues from is the one that call wrote, if any."""
    L = len(ch)
    xyz = [row.copy() for row in ch.xyz[:k]]
    for c in rec["calls"]:
        if "text" not in c:
            break
        kk = len(xyz)
        new = rollout.parse_residues(c["text"], kk)
        if not new:
            break
        last_o = None
        for ln in formats.strip(c["text"]):
            if ln.startswith("ATOM") and len(ln) >= 54 and ln[12:16].strip() == "O" and ln[22:26].strip() == str(kk):
                last_o = [float(ln[30:38]), float(ln[38:46]), float(ln[46:54])]
                break
        xyz[-1][3] = last_o if last_o is not None else rollout.place_o(xyz[-1][1], xyz[-1][2], np.array(new[0][1]["N"]))
        new = new[: L - len(xyz)]
        for i, (_, atoms) in enumerate(new):
            n_next = np.array(new[i + 1][1]["N"]) if i + 1 < len(new) else None
            o = atoms.get("O") or (rollout.place_o(np.array(atoms["CA"]), np.array(atoms["C"]), n_next) if n_next is not None
                                   else np.array(atoms["C"]))
            xyz.append(np.array([atoms["N"], atoms["CA"], atoms["C"], o], dtype=float))
    return np.array(xyz)


def backbone(pdb_text: str) -> np.ndarray:
    """N, CA, C, O of each residue of a PDB text (ESMFold's), (L, 4, 3)."""
    res: dict[int, dict] = {}
    for ln in pdb_text.splitlines():
        if ln.startswith("ATOM") and ln[12:16].strip() in ("N", "CA", "C", "O"):
            res.setdefault(int(ln[22:26]), {})[ln[12:16].strip()] = [float(ln[30:38]), float(ln[38:46]), float(ln[46:54])]
    return np.array([[res[r][a] for a in ("N", "CA", "C", "O")] for r in sorted(res)])


def view_for(rel: bool, seq: pd.DataFrame, e: pd.DataFrame, has: set, chains: dict, recs: dict) -> dict:
    """The protein of one group whose Fable lDDT is nearest the group's median (ties: ESMFold lDDT nearest
    its median), with the truth, Fable and ESMFold C-alphas superposed on the scored residues."""
    fab = seq[(seq.model == "claude-fable-5-2") & (seq.pdb.isin(has) == rel)].merge(e[["pdb", "lddt", "tm"]], on="pdb", suffixes=("", "_esm"))
    fab["d"] = (fab.lddt - fab.lddt.median()).abs().round(6)
    fab["d2"] = (fab.lddt_esm - fab.lddt_esm.median()).abs()
    pick = fab.sort_values(["d", "d2", "pdb"]).iloc[0]
    pdb, ch, rec = pick.pdb, chains[pick.pdb], recs[pick.pdb]
    k, L = rollout.K_C, len(ch)
    true = ch.xyz[:, 1]
    bb = fable_backbone_from_text(rec, ch, k)
    written = len(bb) - k
    stored = np.array(rec["pred"]).reshape(-1, 3, 3)
    assert written == len(stored) and np.allclose(bb[k:, :3], stored, atol=1e-3), "re-parse disagrees with stored prediction"
    fable = np.full((L, 3), np.nan)
    fable[: len(bb)] = bb[:, 1]
    assert abs(rollout.lddt_ca(fable, true, k) - pick.lddt) < 1e-6
    esm_text = (CACHE / f"{hashlib.sha1(ch.seq.encode()).hexdigest()[:16]}.pdb").read_text()
    esm = ca(esm_text)
    assert abs(rollout.lddt_ca(esm, true, k) - pick.lddt_esm) < 1e-6
    esm_bb = backbone(esm_text)
    assert np.allclose(esm_bb[:, 1], esm)

    def moved(x: np.ndarray, fit) -> list:
        """Backbone (n, 4, 3) superposed on the truth by the C-alphas of `fit`, centred on the truth, 2 decimals."""
        pc, qc = x[fit, 1].mean(0), true[fit].mean(0)
        U, _, Vt = np.linalg.svd((x[fit, 1] - pc).T @ (true[fit] - qc))
        R = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt
        out = (x - pc) @ R + qc - true.mean(0)
        assert np.allclose(out[fit, 1] + true.mean(0), superpose(x[:, 1], true, fit)[fit])
        return np.round(out.reshape(len(x), 12), 2).tolist()

    fit = np.arange(k, k + written)  # the scored residues Fable wrote
    return {"rel": rel, "pdb": pdb, "n": L, "given": k, "written": written, "names": list(ch.names),
            "truth": np.round((ch.xyz - true.mean(0)).reshape(L, 12), 2).tolist(),
            "fable": moved(bb, fit), "esmfold": moved(esm_bb, np.arange(k, L)),
            "lddt": {"fable": round(float(pick.lddt), 2), "esmfold": round(float(pick.lddt_esm), 2)},
            "tm": {"fable": round(float(pick.tm), 2), "esmfold": round(float(pick.tm_esm), 2)},
            "group_median": round(float(fab.lddt.median()), 3), "group_n": len(fab)}


def main():
    rng = np.random.default_rng(0)
    s = pd.read_csv("results/c_new/scored.tsv", sep="\t")
    t = pd.read_csv("results/c_new/template.tsv", sep="\t")
    e = pd.read_csv("results/c_new/esmfold.tsv", sep="\t")
    has = set(t[t.template.notna()].pdb)
    seq = s[s.seq == True]  # noqa: E712
    skipped = [m for m, _, _ in MODELS if (seq.model == m).sum() < e.pdb.nunique()]
    if skipped:
        print("not yet fully scored, left out:", skipped)
    models = [x for x in MODELS if x[0] not in skipped]
    groups = []
    for rel, name in ((True, "A known relative exists"), (False, "No known relative")):
        sel = (lambda d: d[d.pdb.isin(has)]) if rel else (lambda d: d[~d.pdb.isin(has)])
        # references first (a structure predictor, and copying the relative), then the models, best first,
        # then the floor: the given 20 continued as one ideal helix
        rows = [row("ESMFold", "esmfold", sel(e), rng)]
        if rel:
            rows.append(row("Copy the relative", "baseline", sel(t), rng))
        llm = sorted((row(lab, key, sel(seq[seq.model == m]), rng) for m, lab, key in models), key=lambda r: -r["med"][0])
        llm[0]["gap"] = True
        helix = row("Ideal helix", "helix", sel(s[s.model == "ideal helix"]), rng)
        helix["gap"] = True
        rows += llm + [helix]
        groups.append({"name": name, "n": int(sel(e).shape[0]), "rows": rows})

    # one protein per group for the 3D views
    chains = {cid: c for cid, _, c in chains_new()}
    recs = {r["pdb"]: r for r in map(json.loads, open("results/c_new/claude-fable-5-2.jsonl")) if r["seq"]}
    views = [view_for(rel, seq, e, has, chains, recs) for rel in (True, False)]

    data = {"groups": groups, "views": views}
    html = FRAG.read_text()
    html = re.sub(r"/\*DATA\*/.*?/\*END\*/", lambda _: "/*DATA*/" + json.dumps(data, separators=(",", ":")) + "/*END*/", html, flags=re.S)
    FRAG.write_text(html)
    for g in groups:
        print(g["name"], g["n"], {r["label"]: r["med"] for r in g["rows"]})
    for v in views:
        print("3D:", v["pdb"], v["n"], v["lddt"], v["tm"], "group median", v["group_median"])


if __name__ == "__main__":
    main()
