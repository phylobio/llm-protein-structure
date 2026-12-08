"""A protein chain's backbone: reading it, its angles, and rebuilding it from them (NeRF)."""

from dataclasses import dataclass, field

import gemmi
import numpy as np

THREE = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
         "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V"}
BACKBONE = ("N", "CA", "C", "O")
# Engh & Huber bond lengths (A), used to rebuild a chain from its angles
BOND = {"N-CA": 1.458, "CA-C": 1.525, "C-N": 1.329}


@dataclass
class Chain:
    """A gap-free run of standard residues. xyz: (L, 4, 3) for N, CA, C, O. b: (L, 4) B-factors.
    auth: author residue numbers, as written in the file."""

    pdb: str
    chain: str
    names: list[str]
    xyz: np.ndarray
    b: np.ndarray
    auth: list[int] = field(default_factory=list)

    @property
    def seq(self) -> str:
        return "".join(THREE[n] for n in self.names)

    def __len__(self) -> int:
        return len(self.names)


def read(path: str, pdb: str, chain: str | None = None, start: int | None = None, end: int | None = None) -> Chain:
    """The backbone of one chain (first model; first conformer of each atom). chain is the author
    chain name (first protein chain if None). start/end, if given, are author residue numbers;
    otherwise the longest gap-free run of standard residues is taken."""
    st = gemmi.read_structure(path)
    st.setup_entities()
    model = st[0]
    ch = model[chain] if chain else next(c for c in model if c.get_polymer().check_polymer_type() in
                                          (gemmi.PolymerType.PeptideL, gemmi.PolymerType.PeptideD))
    runs, cur = [], []
    for res in ch.get_polymer():
        ok = res.name in THREE and all(res.find_atom(a, "*") for a in BACKBONE)
        if ok and cur:
            c_prev = cur[-1].find_atom("C", "*").pos
            ok_link = c_prev.dist(res.find_atom("N", "*").pos) < 2.0
            if not ok_link:
                runs.append(cur)
                cur = []
        if ok:
            cur.append(res)
        elif cur:
            runs.append(cur)
            cur = []
    if cur:
        runs.append(cur)
    if start is not None:
        residues = [r for run in runs for r in run if start <= r.seqid.num <= end]
    else:
        residues = max(runs, key=len)
    xyz = np.array([[list(r.find_atom(a, "*").pos.tolist()) for a in BACKBONE] for r in residues])
    b = np.array([[r.find_atom(a, "*").b_iso for a in BACKBONE] for r in residues])
    return Chain(pdb, ch.name, [r.name for r in residues], xyz, b, [r.seqid.num for r in residues])


def dihedral(p0, p1, p2, p3) -> float:
    b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
    b1 = b1 / np.linalg.norm(b1)
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    return float(np.degrees(np.arctan2(np.dot(np.cross(b1, v), w), np.dot(v, w))))


def angle(p0, p1, p2) -> float:
    a, c = p0 - p1, p2 - p1
    return float(np.degrees(np.arccos(np.clip(np.dot(a, c) / np.linalg.norm(a) / np.linalg.norm(c), -1, 1))))


def internal(xyz: np.ndarray) -> np.ndarray:
    """Per residue i: phi, N-CA-C, psi, omega, CA-C-N, C-N-CA (degrees). The last four describe the
    link to residue i+1 (NaN for the last residue); phi is NaN for the first."""
    L = len(xyz)
    out = np.full((L, 6), np.nan)
    for i in range(L):
        n, ca, c = xyz[i, 0], xyz[i, 1], xyz[i, 2]
        if i > 0:
            out[i, 0] = dihedral(xyz[i - 1, 2], n, ca, c)
        out[i, 1] = angle(n, ca, c)
        if i < L - 1:
            n1, ca1 = xyz[i + 1, 0], xyz[i + 1, 1]
            out[i, 2] = dihedral(n, ca, c, n1)
            out[i, 3] = dihedral(ca, c, n1, ca1)
            out[i, 4] = angle(ca, c, n1)
            out[i, 5] = angle(c, n1, ca1)
    return out


def place(a, b, c, length: float, ang: float, tors: float) -> np.ndarray:
    """The atom d bonded to c with |cd| = length, angle b-c-d = ang and dihedral a-b-c-d = tors."""
    ang, tors = np.radians(ang), np.radians(tors)
    bc = (c - b) / np.linalg.norm(c - b)
    n = np.cross(b - a, bc)
    n /= np.linalg.norm(n)
    m = np.cross(n, bc)
    d2 = np.array([-length * np.cos(ang), length * np.sin(ang) * np.cos(tors), length * np.sin(ang) * np.sin(tors)])
    return c + d2[0] * bc + d2[1] * m + d2[2] * n


def extend(nca_c: np.ndarray, rows: list[tuple]) -> np.ndarray:
    """Rebuild N, CA, C of following residues from the true atoms nca_c ((k, 3, 3), at least the
    last residue) and rows of angles. Row j, for the link from the previous residue into the new
    one: (psi_prev, omega_prev, CA-C-N, C-N-CA, phi_new, N-CA-C_new). Returns (len(rows), 3, 3)."""
    pts = [p for res in nca_c[-2:] for p in res] if len(nca_c) > 1 else list(nca_c[-1])
    if len(pts) == 3:  # a single residue: psi needs no earlier atom (a only fixes the frame's handedness)
        pts = [pts[0] + np.array([0.0, 0.0, 1.0])] + pts
    out = []
    for psi, omega, a_cacn, a_cnca, phi, a_ncac in rows:
        n = place(pts[-3], pts[-2], pts[-1], BOND["C-N"], a_cacn, psi)
        ca = place(pts[-2], pts[-1], n, BOND["N-CA"], a_cnca, omega)
        c = place(pts[-1], n, ca, BOND["CA-C"], a_ncac, phi)
        pts += [n, ca, c]
        out.append([n, ca, c])
    return np.array(out)


def random_pose(seed: int) -> tuple[np.ndarray, np.ndarray]:
    """A random rotation (uniform, from a normalised Gaussian quaternion) and a translation of up to 30 A."""
    rng = np.random.default_rng(seed)
    q = rng.normal(size=4)
    w, x, y, z = q / np.linalg.norm(q)
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    return R, rng.uniform(-30, 30, size=3)


def posed(chain: Chain, seed: int) -> Chain:
    """The chain rotated and moved: centred on its C-alpha centroid, then a random pose."""
    R, t = random_pose(seed)
    xyz = (chain.xyz - chain.xyz[:, 1].mean(0)) @ R.T + t
    return Chain(chain.pdb, chain.chain, chain.names, xyz, chain.b, chain.auth)
