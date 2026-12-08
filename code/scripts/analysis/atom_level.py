"""Atom-level scores of replies already collected -> results/atom_level_a.tsv, results/atom_level_b.tsv. Free.

A (PDB and mmCIF, next residue): the error of each backbone atom the model wrote, in the frame it
saw: the O that finishes residue k, then N, CA, C and O of residue k+1 (angstroms).
B (whole files, all atoms, continue 30 residues): for the first 10 residues written, matched to
the deposited ones by residue number:
- name_ok: the share of residues given the right residue type;
- bb_err / sc_err: median error of backbone atoms (N, CA, C, O) / side-chain atoms (residues with
  the right type only), in the frame the model saw;
- lddt_all: all-atom lDDT of those residues' atoms (every true atom within 15 A, the given 20
  residues included; an atom not written scores 0).

    uv run python scripts/analysis/atom_level.py
"""

import json
from pathlib import Path

import gemmi
import numpy as np
import pandas as pd

from structure_probe import formats, probe
from structure_probe.structure import posed

BACKBONE = ("N", "CA", "C", "O")
N_RES = 10


def atoms_pdb(text: str, after: int, cols: list[str] | None = None) -> dict[int, tuple[str, dict]]:
    """{residue number: (name, {atom: xyz})} for residues numbered above `after` (first conformer)."""
    out: dict[int, tuple[str, dict]] = {}
    for ln in formats.strip(text):
        if cols is None:
            if not ln.startswith(("ATOM", "HETATM")) or len(ln) < 54 or ln[16] not in " A":
                continue
            try:
                num, name, atom = int(ln[22:26]), ln[17:20].strip(), ln[12:16].strip()
                xyz = np.array([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])])
            except ValueError:
                continue
        else:
            t = ln.split()
            if not t or t[0] not in ("ATOM", "HETATM") or len(t) != len(cols):
                continue
            ix = {c: cols.index(c) for c in ("label_atom_id", "label_comp_id", "auth_seq_id", "label_alt_id", "Cartn_x", "Cartn_y", "Cartn_z")}
            if t[ix["label_alt_id"]] not in (".", "A"):
                continue
            try:
                num, name, atom = int(t[ix["auth_seq_id"]]), t[ix["label_comp_id"]], t[ix["label_atom_id"]].strip('"')
                xyz = np.array([float(t[ix[c]]) for c in ("Cartn_x", "Cartn_y", "Cartn_z")])
            except ValueError:
                continue
        if num > after:
            out.setdefault(num, (name, {}))[1].setdefault(atom, xyz)
    return out


def truth_atoms(s, move) -> dict[int, tuple[str, dict]]:
    """Every heavy atom of the chain's residues, by author number, in the frame the model saw."""
    st = gemmi.read_structure(str(probe.FILES / f"{s.pdb}.cif"))
    out = {}
    for r in st[0][s.chain]:
        if r.seqid.icode != " " or r.het_flag == "H":
            continue
        atoms = {}
        for a in r:
            if a.element.name != "H" and a.altloc in ("\x00", "A") and a.name not in atoms:
                atoms[a.name] = np.array(a.pos.tolist())
        if move is not None:
            atoms = {k: move(v[None])[0] for k, v in atoms.items()}
        out[r.seqid.num] = (r.name, atoms)
    return out


def lddt_atoms(pred: dict, true: dict, score_keys: list) -> float:
    """All-atom lDDT over score_keys ((residue, atom) pairs): for each, every other true atom within
    15 A in another residue; distances kept within 0.5/1/2/4 A; a missing atom scores 0."""
    keys = list(true)
    T = np.array([true[k] for k in keys])
    P = np.array([pred.get(k, np.full(3, np.nan)) for k in keys])
    idx = {k: i for i, k in enumerate(keys)}
    scores = []
    for k in score_keys:
        i = idx[k]
        if np.isnan(P[i]).any():
            scores.append(0.0)
            continue
        dt = np.linalg.norm(T - T[i], axis=1)
        nb = [j for j in np.where(dt < 15)[0] if keys[j][0] != k[0]]
        if not nb:
            continue
        dp = np.linalg.norm(P[nb] - P[i], axis=1)
        diff = np.abs(np.where(np.isnan(dp), np.inf, dp) - dt[nb])
        scores.append(float(np.mean([(diff < t).mean() for t in (0.5, 1, 2, 4)])))
    return float(np.mean(scores)) if scores else np.nan


def score_a() -> pd.DataFrame:
    df = probe.structures().set_index("pdb")
    chains, rows = {}, []
    for p in sorted(Path("results/a").glob("*.jsonl")) + sorted(Path("results/a_raw").glob("*.jsonl")):
        for r in map(json.loads, p.open()):
            if "error" in r or r["fmt"] not in ("pdb", "cif"):
                continue
            if r["pdb"] not in chains:
                s = df.loc[r["pdb"]].copy()
                s["pdb"] = r["pdb"]
                chains[r["pdb"]] = posed(probe.chain_of(s), probe.pose_seed(r["pdb"]))
            ch, k = chains[r["pdb"]], r["k"]
            got = atoms_pdb(r["text"], k - 1, formats.CIF_COLUMNS if r["fmt"] == "cif" else None)
            row = {"model": r["model"], "pdb": r["pdb"], "tier": r["tier"], "fmt": r["fmt"]}
            o_k = got.get(k, ("", {}))[1].get("O")
            row["err_O_k"] = float(np.linalg.norm(o_k - ch.xyz[k - 1, 3])) if o_k is not None else np.nan
            nxt = got.get(k + 1, ("", {}))[1]
            for j, a in enumerate(BACKBONE):
                row[f"err_{a}"] = float(np.linalg.norm(nxt[a] - ch.xyz[k, j])) if a in nxt else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def score_b() -> pd.DataFrame:
    df = probe.structures().set_index("pdb")
    rows = []
    for p in sorted(Path("results/b").glob("*.jsonl")) + sorted(Path("results/b_guess").glob("*.jsonl")):
        tag = "+guess" if "guess" in str(p) else ""
        for r in map(json.loads, p.open()):
            if "error" in r or not r["cond"].startswith("file_"):
                continue
            s = df.loc[r["pdb"]].copy()
            s["pdb"] = r["pdb"]
            fmt, frame = r["cond"].split(":")
            ch = probe.chain_of(s)
            move = probe.mover(ch, probe.pose_seed(r["pdb"])) if frame == "moved" else None
            truth = truth_atoms(s, move)
            after = ch.auth[probe.K_B - 1]
            cols = None
            if fmt == "file_cif":
                cols = probe.context_b(s, r["cond"])[2]["cif_columns"]
            got = atoms_pdb(r["text"], after - 1, cols)  # residue K_B's O and side chain are written too
            nums = [n for n in sorted(truth) if after < n <= after + N_RES]
            name_ok, bb, sc = [], [], []
            for n in nums:
                tname, tat = truth[n]
                pname, pat = got.get(n, ("", {}))
                name_ok.append(pname == tname)
                for a, xyz in tat.items():
                    if a in pat:
                        e = float(np.linalg.norm(pat[a] - xyz))
                        (bb if a in BACKBONE else sc if pname == tname else []).append(e)
            # all-atom lDDT over the continued residues; the given residues are the truth
            given = {(n, a): xyz for n, (_, at) in truth.items() if n <= after for a, xyz in at.items()}
            true_all = {(n, a): xyz for n, (_, at) in truth.items() if n <= after + N_RES for a, xyz in at.items()}
            pred_all = dict(given)
            for n in nums:
                if got.get(n, ("", {}))[0] == truth[n][0]:
                    pred_all.update({(n, a): xyz for a, xyz in got[n][1].items() if (n, a) in true_all})
                else:  # a wrong residue type keeps only its backbone
                    pred_all.update({(n, a): xyz for a, xyz in got.get(n, ("", {}))[1].items() if a in BACKBONE and (n, a) in true_all})
            score_keys = [k for k in true_all if k[0] in nums]
            rows.append({"model": r["model"] + tag, "pdb": r["pdb"], "tier": r["tier"], "cond": r["cond"],
                         "residues_written": sum(n in got for n in nums), "name_ok": float(np.mean(name_ok)) if nums else np.nan,
                         "bb_err": float(np.median(bb)) if bb else np.nan, "sc_err": float(np.median(sc)) if sc else np.nan,
                         "lddt_all": lddt_atoms(pred_all, true_all, score_keys)})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    pd.set_option("display.width", 220)
    a = score_a()
    a.to_csv("results/atom_level_a.tsv", sep="\t", index=False)
    print("A: median error (A) of each atom the model wrote, PDB and mmCIF, all tiers")
    print(a.groupby(["model", "fmt"])[["err_O_k", "err_N", "err_CA", "err_C", "err_O"]].median().round(2).to_string())
    b = score_b()
    b.to_csv("results/atom_level_b.tsv", sep="\t", index=False)
    print("\nB: first 10 residues written, whole files")
    print(b.groupby(["model", "cond", "tier"])[["name_ok", "bb_err", "sc_err", "lddt_all"]].median().round(2).to_string())
