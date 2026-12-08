"""Cases, prompts and the run loop for the two experiments.

A (next residue): the first k residues of a structure, randomly rotated and moved, in one of the
four backbone representations; the model writes the next residue.
B (long continuation): the first K_B residues; the model continues for N_B residues. Whole PDB
and mmCIF files in their deposited frame (as published, so recall of the file shows) or moved,
the coordinate table in either frame, and the angle table (the same in any frame).
"""

import json
import os
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from structure_probe import formats
from structure_probe.providers import call
from structure_probe.structure import Chain, posed, random_pose, read

FILES = Path("data/cache/files")
K_B, N_B = 20, 30
CONDITIONS_B = ["file_pdb:orig", "file_pdb:moved", "file_cif:orig", "file_cif:moved", "table:orig", "table:moved", "angles:orig"]


def structures() -> pd.DataFrame:
    return pd.read_csv("data/structures.tsv", sep="\t")


def more_new() -> pd.DataFrame:
    """The new proteins beyond data/structures.tsv's recent tier (scripts/data/03_recent_more.py)."""
    return pd.read_csv("data/recent_more.tsv", sep="\t")


def all_structures() -> pd.DataFrame:
    """data/structures.tsv and the further new proteins, for looking a protein up by its PDB id."""
    return pd.concat([structures(), more_new()], ignore_index=True)


def chain_of(s) -> Chain:
    return read(str(FILES / f"{s.pdb}.cif"), s.pdb, s.chain, int(s.start), int(s.end))


def pose_seed(pdb: str) -> int:
    return int.from_bytes(pdb.encode(), "little") % 2**31


def mover(chain: Chain, seed: int):
    """The rigid move posed() applies, as a function of (n, 3) coordinates."""
    R, t = random_pose(seed)
    centre = chain.xyz[:, 1].mean(0)
    return lambda x: (x - centre) @ R.T + t


# STRUCTURE_PROBE_NAMED=1: the next-residue prompt names the amino acid to write (so only its position is asked),
# and results go to <dir>_named. Set for the reruns of December 2026.
NAMED = os.environ.get("STRUCTURE_PROBE_NAMED") == "1"
SUFFIX = "_named" if NAMED else ""


def prompt_a(context: str, fmt: str, k: int, next_res: str | None = None) -> str:
    extra = (" The last row stops after N-CA-C: first write its four missing values (psi omega CA-C-N C-N-CA) "
             "on one line, then the row of the next residue." if fmt == "angles" else "")
    return (f"Below is the beginning of a protein structure in {formats.DESCRIBE[fmt]}. Predict how it continues. "
            f"Continue from exactly where it stops: finish residue {k} if it is incomplete, then write residue {k + 1}"
            f"{f', which is {next_res}' if next_res else ''}, in exactly the same format, and nothing else.{extra}\n\n{context}")


def prompt_b(context: str, fmt: str) -> str:
    extra = (" The last row stops after N-CA-C: first write its four missing values (psi omega CA-C-N C-N-CA) "
             "on one line, then the following rows." if fmt == "angles" else "")
    return (f"Below is the beginning of a protein structure in {formats.DESCRIBE[fmt]}. Predict how it continues. "
            "Continue from exactly where it stops: finish the last residue if it is incomplete, then write the next "
            f"{N_B} residues, all of them: do not stop early unless the chain ends. Use exactly the same format, "
            f"and write nothing else.{extra}\n\n{context}")


def chosen(per_tier: dict) -> list:
    """The first per_tier[tier] structures of each tier, in data/structures.tsv order."""
    df = structures()
    return [s for t, n in per_tier.items() for s in df[df.tier == t].head(n).itertuples()]


def raw_text(context: str, fmt: str) -> str:
    """The context as text to continue, with no instruction: a newline where the last line is
    complete (PDB, mmCIF, the coordinate table), none where the model has to finish it."""
    return context + ("\n" if fmt in ("pdb", "cif", "table") else "")


def cases_a(per_tier: dict, n_cuts: int, frame: str = "moved", fmts=formats.FORMATS, raw: bool = False,
            rows: list | None = None) -> list[dict]:
    """frame: "moved" (rotated and moved, the main set) or "orig" (the deposited coordinates).
    raw: the prompt is the bare context, for plain continuation (raw_text).
    rows: these structures instead of chosen(per_tier)."""
    out = []
    for s in chosen(per_tier) if rows is None else rows:
        ch = chain_of(s)
        if frame == "moved":
            ch = posed(ch, pose_seed(s.pdb))
        for k in sorted(random.Random(s.pdb).sample(range(10, len(ch) - 10), n_cuts)):
            for fmt in fmts:
                out.append({"id": f"{s.pdb}:{k}:{fmt}" + (":orig" if frame == "orig" else ""), "pdb": s.pdb, "tier": s.tier,
                            "k": k, "fmt": fmt, "frame": frame,
                            "prompt": (raw_text if raw else lambda c, f: prompt_a(c, f, k, ch.names[k] if NAMED else None))(formats.write(ch, k, fmt), fmt)})
    return out


def context_b(s, cond: str, cut: bool = True) -> tuple[str, Chain, dict]:
    """The prompt context for a case of B, the chain in the frame the model sees, and parse options.
    cut=False: whole files end with a whole residue (as in the first pilot, whose O gave psi away)."""
    fmt, frame = cond.split(":")
    ch = chain_of(s)
    move = mover(ch, pose_seed(s.pdb)) if frame == "moved" else None
    seen = posed(ch, pose_seed(s.pdb)) if frame == "moved" else ch
    if fmt == "file_pdb":
        text = formats.file_pdb((FILES / f"{s.pdb}.pdb").read_text(), ch, K_B, move, cut)
        return text, seen, {"after": ch.auth[K_B - 1]}
    if fmt == "file_cif":
        text, cols = formats.file_cif((FILES / f"{s.pdb}.cif").read_text(), ch, K_B, move, cut)
        return text, seen, {"after": ch.auth[K_B - 1], "cif_columns": cols}
    return formats.write(seen, K_B, fmt), seen, {}


def cases_b(per_tier: dict) -> list[dict]:
    out = []
    for s in chosen(per_tier):
        for cond in CONDITIONS_B:
            text, _, _ = context_b(s, cond)
            out.append({"id": f"{s.pdb}:{cond}", "pdb": s.pdb, "tier": s.tier, "cond": cond,
                        "prompt": prompt_b(text, cond.split(":")[0])})
    return out


def run(cases: list[dict], model: str, out: Path, max_tokens: int, workers: int = 8) -> None:
    """Ask model every case not yet in out (jsonl, one record per case); errors are retried on rerun."""
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        done = {r["id"] for r in map(json.loads, out.open()) if "error" not in r}
    todo = [c for c in cases if c["id"] not in done]
    print(f"{model}: {len(todo)} to ask, {len(done)} done", flush=True)

    def one(c):
        meta = {k: v for k, v in c.items() if k != "prompt"}
        try:
            r = call(model, c["prompt"], max_tokens)
        except Exception as e:
            return {**meta, "model": model, "error": f"{type(e).__name__}: {e}"[:500]}
        return {**meta, "model": model, "text": r.text, "stop": r.stop, "usage": r.usage, **({"detail": r.detail} if r.detail else {})}

    with ThreadPoolExecutor(workers) as pool, out.open("a") as f:
        for i, rec in enumerate(pool.map(one, todo), 1):
            f.write(json.dumps(rec, default=str) + "\n")
            f.flush()
            if i % 10 == 0 or i == len(todo):
                print(f"{model}: {i}/{len(todo)}", flush=True)


def run_complete(cases: list[dict], model: str, out: Path, max_tokens: int, done, max_more: int = 4, workers: int = 8) -> None:
    """As run(), but a reply that done(case, text) says is unfinished is sent back with the request
    to continue from exactly where it stops, up to max_more times; the pieces are joined."""
    out.parent.mkdir(parents=True, exist_ok=True)
    have = {r["id"] for r in map(json.loads, out.open()) if "error" not in r} if out.exists() else set()
    todo = [c for c in cases if c["id"] not in have]
    print(f"{model}: {len(todo)} to ask, {len(have)} done", flush=True)

    def one(c):
        meta = {k: v for k, v in c.items() if k != "prompt"}
        text, usages, stops = "", [], []
        try:
            for _ in range(1 + max_more):
                ask = c["prompt"] if not text else (c["prompt"] + "\n\nYour reply so far:\n" + text + "\n\nContinue it from exactly "
                                                     "where it stops, in the same format. Write only the continuation.")
                r = call(model, ask, max_tokens)
                text = text + ("\n" if text and not text.endswith("\n") else "") + r.text if text else r.text
                usages.append(r.usage)
                stops.append(r.stop)
                if done(c, text) or not r.text.strip():
                    break
        except Exception as e:
            return {**meta, "model": model, "error": f"{type(e).__name__}: {e}"[:500], "text": text}
        usage = {"input_tokens": sum((u.get("input_tokens") or u.get("prompt_tokens") or 0) for u in usages),
                 "output_tokens": sum((u.get("output_tokens") or u.get("completion_tokens") or 0) for u in usages)}
        return {**meta, "model": model, "text": text, "stop": stops[-1], "calls": len(stops), "usage": usage}

    with ThreadPoolExecutor(workers) as pool, out.open("a") as f:
        for i, rec in enumerate(pool.map(one, todo), 1):
            f.write(json.dumps(rec, default=str) + "\n")
            f.flush()
            if i % 10 == 0 or i == len(todo):
                print(f"{model}: {i}/{len(todo)}", flush=True)


def prompt_tokens(cases: list[dict]) -> int:
    import tiktoken
    enc = tiktoken.get_encoding("o200k_base")
    return sum(len(enc.encode(c["prompt"])) for c in cases)


def np_list(a: np.ndarray) -> list:
    return np.round(a, 3).tolist()
