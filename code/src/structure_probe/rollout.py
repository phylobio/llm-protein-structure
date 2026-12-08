"""Experiment C: write the rest of a backbone, a chunk at a time, each chunk conditioned on the
model's own earlier chunks (as a language model generates), then score the whole prediction.

Input: the first K_C residues of a rotated structure in PDB format (backbone atoms; the last
residue stops after C), with or without the full sequence. Each call asks for up to CHUNK more
residues, numbered, up to the chain's end; what the model wrote is parsed, rewritten in the same
format (its own residue names without the sequence, the true names with it) and the next call
continues from there. A run stops at the chain's end, when a call adds nothing, or after MAX_CALLS.
Residues never written count as wrong in every score.
"""

import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from structure_probe import formats
from structure_probe.providers import call
from structure_probe.structure import THREE, Chain

K_C, CHUNK, MAX_CALLS = 20, 25, 12
RES_NAME = re.compile(r"ATOM\s*\d+\s+\S{1,4}\s+([A-Z]{3})\s")
GUESS = "Give your best guess even if you are uncertain. Do not explain or refuse. "  # as in llm-bioseq-probe


def prompt(context: str, k: int, end: int, seq: str | None) -> str:
    given = (f"The chain has {len(seq)} residues; its full sequence is:\n{seq}\n" if seq else "")
    return ("Below is the beginning of a protein structure in PDB format (ATOM records of the backbone atoms). "
            f"{given}Predict how it continues. {GUESS}Continue from exactly where it stops: finish residue {k} if it "
            f"is incomplete, then write residues {k + 1} to {end}, in exactly the same format, and nothing else.\n\n{context}")


def residue_name(ln: str) -> str:
    """The residue name of an ATOM record: the three letters after the atom name, else columns 18-20."""
    m = RES_NAME.match(ln)
    return m[1] if m else ln[17:20].strip()


def parse_residues(reply: str, after: int) -> list[tuple[str, dict]]:
    """(residue name, {atom: xyz}) for each residue numbered above `after`, in order, while each has N, CA and C.
    Records are read with formats.pdb_atom (by their fields where separated, else the fixed columns)."""
    res: dict[int, tuple[str, dict]] = {}
    for ln in formats.strip(reply):
        if not ln.startswith("ATOM") or (got := formats.pdb_atom(ln)) is None:
            continue
        num, _, alt, atom, xyz = got
        if num > after and alt in " A":
            res.setdefault(num, (residue_name(ln), {}))[1].setdefault(atom, xyz)
    out, expect = [], after + 1
    for num in sorted(res):
        name, atoms = res[num]
        if num != expect or not all(a in atoms for a in ("N", "CA", "C")):
            break
        out.append((name, atoms))
        expect += 1
    return out


def place_o(ca, c, n_next) -> np.ndarray:
    """A carbonyl O for a residue whose O was not written: in the peptide plane, 1.23 A from C."""
    u = (c - ca) / np.linalg.norm(c - ca) + (c - n_next) / np.linalg.norm(c - n_next)
    return c + 1.23 * u / np.linalg.norm(u)


def rollout(chain: Chain, model: str, with_seq: bool, max_tokens: int = 16000) -> dict:
    """Run one structure to its end. Returns the predicted N, CA, C of residues K_C+1.., the calls and their usage."""
    L = len(chain)
    names = list(chain.names[:K_C])
    xyz = [row.copy() for row in chain.xyz[:K_C]]  # (4, 3) per residue: N, CA, C, O
    calls = []
    while len(xyz) < L and len(calls) < MAX_CALLS:
        k, end = len(xyz), min(len(xyz) + CHUNK, L)
        ctx = Chain(chain.pdb, chain.chain, names, np.array(xyz), np.zeros((k, 4)))
        p = prompt(formats.write(ctx, k, "pdb"), k, end, chain.seq if with_seq else None)
        try:
            r = call(model, p, max_tokens)
            text, stop, usage = r.text, r.stop, r.usage
        except Exception as e:
            calls.append({"k": k, "error": f"{type(e).__name__}: {e}"[:300]})
            break
        new = parse_residues(text, k)
        calls.append({"k": k, "end": end, "added": len(new), "stop": stop, "usage": usage, "text": text})
        if not new:
            break
        last_o = None  # the O of residue k, if the model finished it
        for ln in formats.strip(text):
            got = formats.pdb_atom(ln) if ln.startswith("ATOM") else None
            if got and got[3] == "O" and got[0] == k:
                last_o = got[4]
                break
        xyz[-1][3] = last_o if last_o is not None else place_o(xyz[-1][1], xyz[-1][2], np.array(new[0][1]["N"]))
        for i, (name, atoms) in enumerate(new[: L - len(xyz)]):
            n_next = np.array(new[i + 1][1]["N"]) if i + 1 < len(new) else None
            o = atoms.get("O") or (place_o(np.array(atoms["CA"]), np.array(atoms["C"]), n_next) if n_next is not None
                                   else np.array(atoms["C"]))
            xyz.append(np.array([atoms["N"], atoms["CA"], atoms["C"], o], dtype=float))
            # with the sequence the true name; without it the model's own (ALA if it wrote no standard name)
            names.append(chain.names[len(names)] if with_seq else name if name in THREE else "ALA")
    pred = np.array(xyz)[K_C:, :3]
    return {"pred": np.round(pred, 3).tolist(), "calls": calls, "written": len(pred), "length": L}


def run(chains: list[tuple[str, str, Chain]], model: str, out: Path, workers: int = 6, conds=(True, False),
        max_tokens: int = 16000) -> None:
    """chains: (id, tier, chain in the frame the model sees). One record per (structure, condition);
    conds: which conditions to run (True: given the sequence); max_tokens: per call."""
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {r["id"] for r in map(json.loads, out.open())} if out.exists() else set()
    todo = [(cid, tier, ch, s) for cid, tier, ch in chains for s in conds if f"{cid}:{'seq' if s else 'noseq'}" not in done]
    print(f"{model}: {len(todo)} to run, {len(done)} done", flush=True)

    def one(item):
        cid, tier, ch, s = item
        r = rollout(ch, model, s, max_tokens)
        return {"id": f"{cid}:{'seq' if s else 'noseq'}", "pdb": cid, "tier": tier, "seq": s, "model": model,
                "max_tokens": max_tokens, **r}

    with ThreadPoolExecutor(workers) as pool, out.open("a") as f:
        for i, rec in enumerate(pool.map(one, todo), 1):
            f.write(json.dumps(rec, default=str) + "\n")
            f.flush()
            print(f"{model}: {i}/{len(todo)} {rec['id']} wrote {rec['written']}/{rec['length'] - K_C}", flush=True)


# --- scores ------------------------------------------------------------------------------------

def lddt_ca(pred: np.ndarray, true: np.ndarray, k: int) -> float:
    """lDDT on C-alpha for residues k.. (the predicted part), against every residue within 15 A in
    the truth (the given part included). pred holds the whole chain; rows of NaN are residues the
    model never wrote, which score 0."""
    dt = np.linalg.norm(true[:, None] - true[None], axis=-1)
    dp = np.linalg.norm(pred[:, None] - pred[None], axis=-1)
    scores = []
    for i in range(k, len(true)):
        nb = [j for j in range(len(true)) if j != i and abs(j - i) > 0 and dt[i, j] < 15]
        if not nb:
            continue
        if np.isnan(pred[i]).any():
            scores.append(0.0)
            continue
        diff = np.abs(dp[i, nb] - dt[i, nb])
        diff = np.where(np.isnan(diff), np.inf, diff)
        scores.append(np.mean([(diff < t).mean() for t in (0.5, 1, 2, 4)]))
    return float(np.mean(scores))


def kabsch(P: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """P superposed on Q."""
    pc, qc = P.mean(0), Q.mean(0)
    U, _, Vt = np.linalg.svd((P - pc).T @ (Q - qc))
    d = np.sign(np.linalg.det(U @ Vt))
    R = U @ np.diag([1, 1, d]) @ Vt
    return (P - pc) @ R + qc


def rmsd_ca(pred: np.ndarray, true: np.ndarray) -> float:
    """C-alpha RMSD after the best superposition, over the residues written (NaN rows skipped)."""
    ok = ~np.isnan(pred).any(1)
    if ok.sum() < 3:
        return float("nan")
    return float(np.sqrt(((kabsch(pred[ok], true[ok]) - true[ok]) ** 2).sum(1).mean()))


def tm_score(pred: np.ndarray, true: np.ndarray) -> float:
    """TM-score of the predicted C-alphas against the truth, normalised by the number of residues to
    predict (missing ones add 0). Superposition: the best of Kabsch fits on all and on 8-residue
    windows, refined as in TM-score's search (a simplified version)."""
    L = len(true)
    ok = ~np.isnan(pred).any(1)
    if ok.sum() < 3:
        return 0.0
    d0 = max(1.24 * (max(L, 19) - 15) ** (1 / 3) - 1.8, 0.5)
    P, Q = pred[ok], true[ok]
    best = 0.0
    seeds = [np.arange(len(P))] + [np.arange(i, min(i + 8, len(P))) for i in range(0, max(len(P) - 3, 1), 4)]
    for idx in seeds:
        for _ in range(5):
            if len(idx) < 3:
                break
            pc, qc = P[idx].mean(0), Q[idx].mean(0)
            U, _, Vt = np.linalg.svd((P[idx] - pc).T @ (Q[idx] - qc))
            d = np.sign(np.linalg.det(U @ Vt))
            R = U @ np.diag([1, 1, d]) @ Vt
            dist = np.linalg.norm((P - pc) @ R + qc - Q, axis=1)
            best = max(best, float((1 / (1 + (dist / d0) ** 2)).sum() / L))
            idx = np.where(dist < max(d0, 4.0))[0]
    return best
