"""Layer 2: read a given structure. Two conformations of one sequence, written five ways, with
questions whose answers come from the experimental coordinates.

Residues: those present in both conformations with the same residue type and all of N, CA, C
and O, numbered from 1 in author order (a gap in the author numbering stays a gap). Each
conformation is rotated and moved on its own, so the two never share a frame.

Representations:
- pdb: PDB ATOM records of the backbone (N, CA, C, O);
- angles: one row per residue, phi, psi, omega and the three backbone bond angles (degrees),
  with a break row where residues are missing;
- layered: the structure from the whole to its parts. Segments (helix H, strand E, loop L, from
  phi/psi runs; at most 16 residues) with their C-alpha centre, unit axis and length; then each
  residue's C-alpha offset from its segment's centre, with phi and psi;
- layered_contacts: layered, plus every pair of segments whose closest C-alphas are within 8 A
  (the segment-level layout; no residue pair is listed);
- seq: the sequence only (numbered the same way).
"""

import json
import random
import re
from dataclasses import dataclass

import gemmi
import numpy as np

from structure_probe.structure import THREE, angle, dihedral, random_pose

FORMATS = ("pdb", "angles", "layered", "layered_contacts", "seq")
DESCRIBE = {
    "pdb": "PDB format (ATOM records of the backbone atoms)",
    "angles": "a table of backbone torsion and bond angles (degrees)",
    "layered": "a layered text format, from the whole structure to its parts",
    "layered_contacts": "a layered text format, from the whole structure to its parts",
    "seq": "its amino acid sequence only (no coordinates)",
}
FLIP_GAP, MIN_SEP = 3.0, 8  # a triplet's two distances differ by at least FLIP_GAP A; residues at least MIN_SEP apart


@dataclass
class Conf:
    num: list[int]  # residue numbers from 1, gaps kept
    names: list[str]
    xyz: np.ndarray  # (L, 4, 3) N, CA, C, O


def residues(path: str, entity: str) -> dict[int, tuple[str, np.ndarray]]:
    """{author number: (name, (4, 3) backbone)} of the entity's first chain."""
    st = gemmi.read_structure(path)
    st.setup_entities()
    eid = entity.split("_")[1]
    ent = next(e for e in st.entities if e.name == eid)
    chain = next(sub for sub in st[0].subchains() if sub.subchain_id() in ent.subchains)
    out = {}
    for r in chain:
        if r.seqid.icode != " " or r.name not in THREE:
            continue
        atoms = [r.find_atom(a, "*") for a in ("N", "CA", "C", "O")]
        if all(atoms):
            out.setdefault(r.seqid.num, (r.name, np.array([a.pos.tolist() for a in atoms])))
    return out


def pair(path_a: str, ent_a: str, path_b: str, ent_b: str, seed: int) -> tuple[Conf, Conf]:
    ra, rb = residues(path_a, ent_a), residues(path_b, ent_b)
    common = sorted(n for n in ra if n in rb and ra[n][0] == rb[n][0])
    num = [n - common[0] + 1 for n in common]
    confs = []
    for k, rr in enumerate((ra, rb)):
        xyz = np.array([rr[n][1] for n in common])
        R, t = random_pose(seed * 2 + k)
        xyz = (xyz - xyz[:, 1].mean(0)) @ R.T + t
        confs.append(Conf(num, [rr[n][0] for n in common], xyz))
    return confs[0], confs[1]


# --- writing ------------------------------------------------------------------------------------

def torsions(c: Conf) -> np.ndarray:
    """(L, 6): phi, psi, omega, N-CA-C, CA-C-N, C-N-CA; NaN across gaps and at the ends."""
    L, out = len(c.num), np.full((len(c.num), 6), np.nan)
    for i in range(L):
        n, ca, cc = c.xyz[i, :3]
        out[i, 3] = angle(n, ca, cc)
        if i > 0 and c.num[i - 1] == c.num[i] - 1:
            out[i, 0] = dihedral(c.xyz[i - 1, 2], n, ca, cc)
        if i < L - 1 and c.num[i + 1] == c.num[i] + 1:
            n1, ca1 = c.xyz[i + 1, 0], c.xyz[i + 1, 1]
            out[i, 1], out[i, 2] = dihedral(n, ca, cc, n1), dihedral(ca, cc, n1, ca1)
            out[i, 4], out[i, 5] = angle(ca, cc, n1), angle(cc, n1, ca1)
    return out


def segments(c: Conf) -> list[tuple[int, int, str]]:
    """(first index, last index, H/E/L): runs of helix (4+) and strand (3+) phi/psi, the rest loop;
    a break in the chain ends a segment; segments longer than 16 residues are split."""
    t = torsions(c)
    ss = []
    for phi, psi in t[:, :2]:
        if -100 <= phi <= -30 and -80 <= psi <= -10:
            ss.append("H")
        elif -180 <= phi <= -45 and (psi >= 90 or psi <= -150):
            ss.append("E")
        else:
            ss.append("L")
    for kind, minimum in (("H", 4), ("E", 3)):  # short runs become loop
        i = 0
        while i < len(ss):
            j = i
            while j < len(ss) and ss[j] == kind:
                j += 1
            if 0 < j - i < minimum:
                ss[i:j] = ["L"] * (j - i)
            i = max(j, i + 1)
    segs, start = [], 0
    for i in range(1, len(ss) + 1):
        if i == len(ss) or ss[i] != ss[start] or c.num[i] != c.num[i - 1] + 1 or i - start == 16:
            segs.append((start, i - 1, ss[start]))
            start = i
    return segs


def write(c: Conf, fmt: str) -> str:
    seq = "".join(THREE[n] for n in c.names)
    if fmt == "seq":
        rows = ["res aa"] + [f"{n} {THREE[name]}" for n, name in zip(c.num, c.names)]
        return "\n".join(rows)
    if fmt == "pdb":
        rows, serial = [], 1
        for i, (n, name) in enumerate(zip(c.num, c.names)):
            for j, atom in enumerate(("N", "CA", "C", "O")):
                x, y, z = c.xyz[i, j]
                rows.append(f"ATOM  {serial:5d}  {atom:<3s} {name:3s} A{n:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           {atom[0]}")
                serial += 1
        return "\n".join(rows)
    t = torsions(c)
    f = lambda v: "-" if np.isnan(v) else f"{v:.1f}"  # noqa: E731
    if fmt == "angles":
        rows = ["# Backbone angles in degrees. psi, omega, CA-C-N and C-N-CA describe the link to the next residue.",
                "res aa phi psi omega N-CA-C CA-C-N C-N-CA"]
        for i, (n, name) in enumerate(zip(c.num, c.names)):
            if i and n != c.num[i - 1] + 1:
                rows.append(f"# chain break: residues {c.num[i - 1] + 1}-{n - 1} missing")
            rows.append(f"{n} {THREE[name]} " + " ".join(f(v) for v in t[i]))
        return "\n".join(rows)
    if fmt in ("layered", "layered_contacts"):
        segs = segments(c)
        ca = c.xyz[:, 1]
        rows = ["# Level 1: segments (H helix, E strand, L loop). C-alpha centre (A), unit axis, length along the axis (A).",
                "seg first last type cx cy cz ax ay az length"]
        centres = []
        for k, (i, j, kind) in enumerate(segs):
            pts = ca[i:j + 1]
            centre = pts.mean(0)
            if len(pts) > 2:
                axis = np.linalg.svd(pts - centre)[2][0]
                axis = axis if np.dot(axis, pts[-1] - pts[0]) >= 0 else -axis
            elif len(pts) == 2:
                axis = (pts[1] - pts[0]) / np.linalg.norm(pts[1] - pts[0])
            else:
                axis = np.zeros(3)
            proj = (pts - centre) @ axis
            centres.append(centre)
            rows.append(f"S{k + 1} {c.num[i]} {c.num[j]} {kind} " + " ".join(f"{v:.1f}" for v in centre) + " "
                        + " ".join(f"{v:.2f}" for v in axis) + f" {proj.max() - proj.min():.1f}")
        if fmt == "layered_contacts":
            rows += ["# Segment contacts: pairs of segments whose closest C-alphas are within 8 A (closest distance, A).",
                     "seg seg distance"]
            for a in range(len(segs)):
                for b in range(a + 2, len(segs)):
                    pa, pb = ca[segs[a][0]:segs[a][1] + 1], ca[segs[b][0]:segs[b][1] + 1]
                    dmin = np.linalg.norm(pa[:, None] - pb[None], axis=-1).min()
                    if dmin < 8:
                        rows.append(f"S{a + 1} S{b + 1} {dmin:.1f}")
        rows += ["# Level 2: residues. C-alpha offset from its segment's centre (A), and phi, psi (degrees).",
                 "res aa seg dx dy dz phi psi"]
        for k, (i, j, _) in enumerate(segs):
            for r in range(i, j + 1):
                d = ca[r] - centres[k]
                rows.append(f"{c.num[r]} {THREE[c.names[r]]} S{k + 1} " + " ".join(f"{v:.1f}" for v in d)
                            + f" {f(t[r, 0])} {f(t[r, 1])}")
        return "\n".join(rows)
    raise ValueError(fmt)


# --- questions ----------------------------------------------------------------------------------

def dist(c: Conf, i: int, j: int) -> float:
    return float(np.linalg.norm(c.xyz[i, 1] - c.xyz[j, 1]))


def triplets(a: Conf, b: Conf, rng: random.Random, n_flip: int = 4, n_stable: int = 2) -> tuple[list, list]:
    """n_flip flip triplets (B closer to A in one conformation, C in the other, both by FLIP_GAP)
    and n_stable stable ones (the same answer in both, by FLIP_GAP), as index triples; residues at
    least MIN_SEP apart in sequence, one triplet of each kind per anchor."""
    L = len(a.num)
    da = np.linalg.norm(a.xyz[:, None, 1] - a.xyz[None, :, 1], axis=-1)
    db = np.linalg.norm(b.xyz[:, None, 1] - b.xyz[None, :, 1], axis=-1)
    flips, stable = [], []
    anchors = list(range(L))
    rng.shuffle(anchors)
    for A in anchors:
        others = [x for x in range(L) if abs(x - A) >= MIN_SEP]
        rng.shuffle(others)
        for B in others[:60]:
            for C in others[:60]:
                if B >= C or abs(B - C) < MIN_SEP:
                    continue
                ga, gb = da[A, C] - da[A, B], db[A, C] - db[A, B]
                if len(flips) < n_flip and ga * gb < 0 and min(abs(ga), abs(gb)) >= FLIP_GAP and all(t[0] != A for t in flips):
                    flips.append((A, B, C))
                elif len(stable) < n_stable and ga * gb > 0 and min(abs(ga), abs(gb)) >= FLIP_GAP and all(t[0] != A for t in stable):
                    stable.append((A, B, C))
        if len(flips) == n_flip and len(stable) == n_stable:
            break
    return flips, stable


def questions(a: Conf, b: Conf, seed: int) -> list[dict] | None:
    """The question set shared by both conformations (residue indices; answers per conformation are
    computed by answers()). None if the pair has fewer than four flip triplets."""
    rng = random.Random(seed)
    flips, stable = triplets(a, b, rng)
    if len(flips) < 4 or len(stable) < 2:
        return None
    L = len(a.num)
    qs = []
    i = rng.randrange(L)
    qs.append({"kind": "readout_aa", "i": i})
    qs.append({"kind": "readout_format", "i": rng.randrange(1, L - 1)})
    near = rng.randrange(L - 4)
    qs.append({"kind": "distance", "i": near, "j": near + rng.choice([2, 3, 4])})
    far = sorted(rng.sample(range(L), 2))
    while far[1] - far[0] < 20:
        far = sorted(rng.sample(range(L), 2))
    qs.append({"kind": "distance", "i": far[0], "j": far[1]})
    for kind, trip in (("flip", flips), ("stable", stable)):
        for A, B, C in trip:
            if rng.random() < 0.5:  # which of the two is listed first
                B, C = C, B
            qs.append({"kind": kind, "A": A, "B": B, "C": C})
    rng.shuffle(qs[4:])
    return qs


def questions_b(a: Conf, b: Conf, seed: int) -> list[dict] | None:
    """Part B (answer without calculating): 12 flip and 8 stable triplets, 4 nearest-residue
    questions and 2 neighbour counts. None if the pair has too few flips."""
    rng = random.Random(seed + 1)
    flips, stable = triplets(a, b, rng, 12, 8)
    if len(flips) < 12 or len(stable) < 8:
        return None
    L = len(a.num)
    qs = [{"kind": kind, "A": A, "B": B, "C": C} if rng.random() < 0.5 else {"kind": kind, "A": A, "B": C, "C": B}
          for kind, trip in (("flip", flips), ("stable", stable)) for A, B, C in trip]
    qs += [{"kind": "nearest", "i": i} for i in rng.sample(range(L), 4)]
    qs += [{"kind": "count10", "i": i} for i in rng.sample(range(L), 2)]
    rng.shuffle(qs)
    return qs


def nearest(c: Conf, i: int) -> list[int]:
    """Residue numbers by C-alpha distance from residue i, nearest first, excluding residues
    within MIN_SEP - 1 positions along the chain."""
    d = np.linalg.norm(c.xyz[:, 1] - c.xyz[i, 1], axis=1)
    order = [j for j in np.argsort(d) if abs(c.num[j] - c.num[i]) >= MIN_SEP]
    return [c.num[j] for j in order]


def answers(c: Conf, qs: list[dict], fmt: str) -> list:
    t = torsions(c)
    out = []
    for q in qs:
        if q["kind"] == "readout_aa":
            out.append(THREE[c.names[q["i"]]])
        elif q["kind"] == "readout_format":
            i = q["i"]
            out.append(round(float(c.xyz[i, 1, 0]), 1) if fmt == "pdb" else round(float(t[i, 0]), 1) if fmt == "angles"
                       else next(f"S{k + 1}" for k, (s, e, _) in enumerate(segments(c)) if s <= i <= e)
                       if fmt.startswith("layered") else THREE[c.names[i]])
        elif q["kind"] == "distance":
            out.append(round(dist(c, q["i"], q["j"]), 1))
        elif q["kind"] == "nearest":
            out.append(nearest(c, q["i"])[:3])  # scored right if the answer is among the three nearest
        elif q["kind"] == "count10":
            out.append(int((np.linalg.norm(c.xyz[:, 1] - c.xyz[q["i"], 1], axis=1) < 10).sum() - 1))
        else:
            out.append(c.num[q["B"] if dist(c, q["A"], q["B"]) < dist(c, q["A"], q["C"]) else q["C"]])
    return out


def ask(c: Conf, qs: list[dict], fmt: str) -> str:
    n = lambda i: c.num[i]  # noqa: E731
    lines = []
    for k, q in enumerate(qs, 1):
        if q["kind"] == "readout_aa":
            lines.append(f"q{k}. What amino acid is residue {n(q['i'])}? Answer with its one-letter code.")
        elif q["kind"] == "readout_format":
            if fmt == "seq":
                lines.append(f"q{k}. What amino acid is residue {n(q['i'])}? Answer with its one-letter code.")
            else:
                what = {"pdb": f"the x coordinate of the C-alpha of residue {n(q['i'])}",
                        "angles": f"the phi angle of residue {n(q['i'])}"}.get(fmt, f"the segment that contains residue {n(q['i'])} (its label, like S3)")
                lines.append(f"q{k}. What is {what}?")
        elif q["kind"] == "distance":
            lines.append(f"q{k}. What is the distance between the C-alphas of residues {n(q['i'])} and {n(q['j'])}, in angstroms?")
        elif q["kind"] == "nearest":
            lines.append(f"q{k}. Which residue, at least {MIN_SEP} positions away along the chain, has its C-alpha closest to the "
                         f"C-alpha of residue {n(q['i'])}? Answer with the residue number.")
        elif q["kind"] == "count10":
            lines.append(f"q{k}. How many other residues have their C-alpha within 10 angstroms of the C-alpha of residue {n(q['i'])}?")
        else:
            lines.append(f"q{k}. Which C-alpha is closer to the C-alpha of residue {n(q['A'])}: that of residue {n(q['B'])} "
                         f"or that of residue {n(q['C'])}? Answer with the residue number.")
    return "\n".join(lines)


def prompt(c: Conf, qs: list[dict], fmt: str, calculate: bool = True) -> str:
    """calculate=False (part B): answer from a reading of the structure, with no calculation or working."""
    guess = " If the structure is not given, give your best guess." if fmt == "seq" else ""
    how = ("" if calculate else " Answer from your reading of the structure, at a glance: do not calculate distances or write "
           "any working.")
    keys = ", ".join(f'"q{k}": ...' for k in range(1, len(qs) + 1))
    return (f"Below is a protein structure in {DESCRIBE[fmt]}. Answer the questions about this structure without using any tools.{guess}{how} "
            f"Reply with one JSON object and nothing else: {{{keys}}}\n\n{write(c, fmt)}\n\nQuestions:\n{ask(c, qs, fmt)}")


def parse(reply: str, n: int) -> list:
    """The answers to q1..qn from the last JSON object in the reply (None where missing)."""
    found = re.findall(r"\{[^{}]*\}", reply, re.S)
    for block in reversed(found):
        try:
            d = json.loads(block)
        except json.JSONDecodeError:
            continue
        return [d.get(f"q{k}") for k in range(1, n + 1)]
    return [None] * n
