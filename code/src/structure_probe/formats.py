"""Write a chain's first k residues in one representation; read a model's continuation back to
N, CA, C coordinates in the same frame.

Representations of the backbone (N, CA, C, O; the tables have no O). The PDB and mmCIF texts stop
after C of residue k: its O lies anti to N of residue k+1, so it would give psi(k) away.
- pdb: PDB ATOM records, residues numbered from 1, chain A;
- cif: an mmCIF _atom_site loop with the columns a wwPDB file has;
- table: one row per residue, the x, y, z of N, CA and C in angstroms, two decimals;
- angles: one row per residue, the backbone torsions and bond angles in degrees, one decimal,
  which rebuild the chain with standard bond lengths (NeRF). The row of residue k is cut after
  the angles that belong to residue k alone (phi, N-CA-C): psi, omega and the two link angles
  depend on residue k+1, so the continuation starts with them.

Whole files (file_pdb, file_cif) are the deposited ATOM records of the chain, all atoms, as
written in the file or with the coordinates moved.
"""

import re

import numpy as np

from structure_probe.structure import Chain, extend, internal

FORMATS = ("pdb", "cif", "table", "table_o", "angles")
DESCRIBE = {
    "pdb": "PDB format (ATOM records of the backbone atoms)",
    "cif": "mmCIF format (the atom_site loop, backbone atoms)",
    "table": "a table of backbone atom coordinates (x, y, z in angstroms)",
    "table_o": "a table of backbone atom coordinates (x, y, z in angstroms)",
    "angles": "a table of backbone torsion and bond angles (degrees)",
    "file_pdb": "PDB format (ATOM records)",
    "file_cif": "mmCIF format (the atom_site loop)",
}
CIF_COLUMNS = ["group_PDB", "id", "type_symbol", "label_atom_id", "label_alt_id", "label_comp_id", "label_asym_id",
               "label_entity_id", "label_seq_id", "pdbx_PDB_ins_code", "Cartn_x", "Cartn_y", "Cartn_z", "occupancy",
               "B_iso_or_equiv", "pdbx_formal_charge", "auth_seq_id", "auth_comp_id", "auth_asym_id", "auth_atom_id",
               "pdbx_PDB_model_num"]
ANGLES_HEADER = (
    "# Backbone angles in degrees. phi and N-CA-C belong to residue i; psi, omega, CA-C-N and C-N-CA\n"
    "# describe the link from residue i to residue i+1. Bond lengths: N-CA 1.458, CA-C 1.525, C-N 1.329 A.\n"
    "res aa phi N-CA-C psi omega CA-C-N C-N-CA"
)
TABLE_HEADER = "res aa N_x N_y N_z CA_x CA_y CA_z C_x C_y C_z"
TABLE_O_HEADER = TABLE_HEADER + " O_x O_y O_z"


def pdb_line(serial: int, atom: str, resname: str, resnum: int, xyz, b: float, chain: str = "A") -> str:
    name = f" {atom:<3s}" if len(atom) < 4 else atom
    return (f"ATOM  {serial:5d} {name} {resname:3s} {chain}{resnum:4d}    "
            f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}{1.0:6.2f}{b:6.2f}          {atom[0]:>2s}")


def write(chain: Chain, k: int, fmt: str) -> str:
    """The first k residues of chain in fmt (one of FORMATS)."""
    rows = []
    if fmt == "pdb":
        serial = 1
        for i in range(k):
            for j, atom in enumerate(("N", "CA", "C", "O")[: 3 if i == k - 1 else 4]):
                rows.append(pdb_line(serial, atom, chain.names[i], i + 1, chain.xyz[i, j], chain.b[i, j]))
                serial += 1
        return "\n".join(rows)
    if fmt == "cif":
        rows = ["loop_"] + [f"_atom_site.{c}" for c in CIF_COLUMNS]
        serial = 1
        for i in range(k):
            for j, atom in enumerate(("N", "CA", "C", "O")[: 3 if i == k - 1 else 4]):
                x, y, z = chain.xyz[i, j]
                rows.append(f"ATOM {serial} {atom[0]} {atom} . {chain.names[i]} A 1 {i + 1} ? {x:.3f} {y:.3f} {z:.3f} "
                            f"1.00 {chain.b[i, j]:.2f} ? {i + 1} {chain.names[i]} A {atom} 1")
                serial += 1
        return "\n".join(rows)
    if fmt == "table":
        rows = [TABLE_HEADER]
        for i in range(k):
            rows.append(f"{i + 1} {chain.seq[i]} " + " ".join(f"{v:.2f}" for v in chain.xyz[i, :3].ravel()))
        return "\n".join(rows)
    if fmt == "table_o":  # as table, plus O; the row of residue k stops before O
        rows = [TABLE_O_HEADER]
        for i in range(k):
            n = 3 if i == k - 1 else 4
            rows.append(f"{i + 1} {chain.seq[i]} " + " ".join(f"{v:.2f}" for v in chain.xyz[i, :n].ravel()))
        return "\n".join(rows)
    if fmt == "angles":
        ang = internal(chain.xyz)
        rows = [ANGLES_HEADER]
        for i in range(k):
            phi = "-" if i == 0 else f"{ang[i, 0]:.1f}"
            row = f"{i + 1} {chain.seq[i]} {phi} {ang[i, 1]:.1f}"
            if i < k - 1:
                row += " " + " ".join(f"{v:.1f}" for v in ang[i, 2:])
            rows.append(row)
        return "\n".join(rows)
    raise ValueError(fmt)


def numbers(tokens: list[str]) -> list[float] | None:
    try:
        return [float(t) for t in tokens]
    except ValueError:
        return None


def strip(reply: str) -> list[str]:
    """The reply's lines, without code fences."""
    return [ln.rstrip() for ln in reply.splitlines() if not ln.strip().startswith("```")]


# An ATOM/HETATM record read by its fields: serial, atom name, residue name, chain, residue number,
# x, y, z. Fields are separated by spaces, or a minus sign starts the next coordinate
# ("-98.923-124.630", as the fixed columns allow). No alternate location or insertion code.
_SEP = r"(?:\s+|(?=-))"
PDB_FIELDS = re.compile(rf"(?:ATOM|HETATM)\s*\d+\s+(\S{{1,4}})\s+[A-Z]{{3}}\s+[A-Za-z]\s*(-?\d+)"
                        rf"\s+(-?\d+\.\d+){_SEP}(-?\d+\.\d+){_SEP}(-?\d+\.\d+)(?:\s|$)")


def pdb_atom(ln: str) -> tuple | None:
    """(residue number, insertion code, alternate location, atom name, xyz) of an ATOM/HETATM record.
    Read by its fields where they are all separated (models do not always keep the fixed columns:
    a shifted record read by column gives wrong or no numbers); else by the fixed columns."""
    m = PDB_FIELDS.match(ln)
    if m:
        return int(m[2]), " ", " ", m[1], [float(m[i]) for i in (3, 4, 5)]
    if len(ln) < 54:
        return None
    try:
        return int(ln[22:26]), ln[26], ln[16], ln[12:16].strip(), [float(ln[30:38]), float(ln[38:46]), float(ln[46:54])]
    except ValueError:
        return None


def parse_pdb(reply: str, after: int) -> np.ndarray:
    """N, CA, C of each residue in ATOM/HETATM records numbered above `after`, in order of
    appearance; stops at the first residue without all three."""
    res: dict[tuple, dict] = {}
    for ln in strip(reply):
        if not ln.startswith(("ATOM", "HETATM")) or (got := pdb_atom(ln)) is None:
            continue
        num, ins, alt, atom, xyz = got
        if num <= after or alt not in " A":  # first conformer only
            continue
        res.setdefault((num, ins), {}).setdefault(atom, xyz)
    return _complete(res.values())


def parse_cif(reply: str, after: int, columns: list[str]) -> np.ndarray:
    """As parse_pdb, for atom_site rows with the given columns (auth_seq_id numbering)."""
    ix = {c: columns.index(c) for c in ("label_atom_id", "auth_seq_id", "Cartn_x", "Cartn_y", "Cartn_z")}
    alt = columns.index("label_alt_id")
    res: dict[str, dict] = {}
    for ln in strip(reply):
        t = ln.split()
        if t and t[0] in ("ATOM", "HETATM") and len(t) == len(columns) + 1 and "auth_atom_id" in columns:
            # one column too many before the coordinates (x read from the start is not a number):
            # the columns from x on are read from the end, if the atom name agrees at both ends
            t = t[:ix["Cartn_x"]] + t[ix["Cartn_x"] + 1:] if (
                numbers([t[ix["Cartn_x"]]]) is None
                and t[ix["label_atom_id"]] == t[columns.index("auth_atom_id") + 1]) else t
        if not t or t[0] not in ("ATOM", "HETATM") or len(t) != len(columns):
            continue
        xyz = numbers([t[ix["Cartn_x"]], t[ix["Cartn_y"]], t[ix["Cartn_z"]]])
        try:
            num = int(t[ix["auth_seq_id"]])
        except ValueError:
            continue
        if xyz is None or num <= after or t[alt] not in (".", "A"):
            continue
        res.setdefault(num, {}).setdefault(t[ix["label_atom_id"]].strip('"'), xyz)
    return _complete(res.values())


def _complete(residues) -> np.ndarray:
    out = []
    for atoms in residues:
        if not all(a in atoms for a in ("N", "CA", "C")):
            break
        out.append([atoms["N"], atoms["CA"], atoms["C"]])
    return np.array(out).reshape(-1, 3, 3)


def parse_table(reply: str, after: int, widths: tuple = (11,)) -> np.ndarray:
    """Rows numbered from after + 1, in order. A row may be a markdown or HTML table row, and may end
    a line that starts with something else ("-27.93 14.84 29.46 12 K ...": the rest of the previous
    row, then the row)."""
    out, expect = [], after + 1
    for ln in strip(reply):
        t = re.sub(r"<[^>]*>", " ", ln).replace(",", " ").replace("|", " ").split()
        w = next((w for w in widths if len(t) > w and t[-w] == str(expect) and re.fullmatch(r"[A-Za-z]", t[1 - w])), None)
        t = t[-w:] if w and not (len(t) in widths and t[0] == str(expect)) else t
        if len(t) not in widths or t[0] != str(expect):
            continue
        xyz = numbers(t[2:11])
        if xyz is None:
            break
        out.append(np.reshape(xyz, (3, 3)))
        expect += 1
    return np.array(out).reshape(-1, 3, 3)


def parse_angles(reply: str, context: np.ndarray, k: int) -> np.ndarray:
    """Rebuild from the true N, CA, C of residues 1..k (context) and the reply: first the four
    link angles that finish row k (alone, or with row k written out again), then rows k+1, ..."""
    lines = [ln.replace(",", " ").split() for ln in strip(reply)]
    lines = [t for t in lines if t]
    link, rows, expect = None, [], k + 1
    for t in lines:
        if link is None:
            if len(t) > 4 and t[-5].endswith(":") and numbers(t[-4:]):  # "12 psi omega CA-C-N C-N-CA: 8.5 ..."
                t = t[-4:]
            if len(t) == 4 and numbers(t):
                link = numbers(t)
            elif len(t) == 8 and t[0] == str(k) and numbers(t[2:]):
                link = numbers(t[4:])
            continue
        if len(t) not in (4, 8) or t[0] != str(expect):
            continue
        v = numbers([x for x in t[2:] if x != "-"]) if len(t) == 8 else numbers(t[2:])
        if v is None or len(v) < 2:
            break
        rows.append(v)
        expect += 1
    if link is None:
        return np.zeros((0, 3, 3))
    built = []
    for r in rows:
        built.append((link[0], link[1], link[2], link[3], r[0], r[1]))
        if len(r) < 6:
            break
        link = r[2:6]
    return extend(context[:k], built) if built else np.zeros((0, 3, 3))


def parse(reply: str, fmt: str, context: np.ndarray, k: int, after: int | None = None,
          cif_columns: list[str] | None = None) -> np.ndarray:
    """Predicted N, CA, C (n, 3, 3) of the residues after the first k. context: true (L, 3+, 3)
    coordinates in the frame the model saw. after: the last residue number in the context
    (k for the backbone formats; the author number for whole files)."""
    after = k if after is None else after
    if fmt in ("pdb", "file_pdb"):
        return parse_pdb(reply, after)
    if fmt in ("cif", "file_cif"):
        return parse_cif(reply, after, cif_columns or CIF_COLUMNS)
    if fmt == "table":
        return parse_table(reply, after)
    if fmt == "table_o":
        return parse_table(reply, after, (14, 11))
    if fmt == "angles":
        return parse_angles(reply, context[:, :3], k)
    raise ValueError(fmt)


# --- whole deposited files -------------------------------------------------------------------

def file_pdb(text: str, chain: Chain, k: int, move=None, cut: bool = True) -> str:
    """The chain's ATOM records from a PDB-format file, up to its k-th residue (first model), with
    coordinates passed through move (an (n, 3) -> (n, 3) function) if given. cut: the k-th residue
    stops after its C atom (its O would give psi away), as in write()."""
    last = chain.auth[k - 1]
    out = []
    for ln in text.splitlines():
        if ln.startswith("ENDMDL"):
            break
        if not ln.startswith("ATOM") or ln[21] != chain.chain:
            continue
        num = int(ln[22:26])
        if num < chain.auth[0]:
            continue
        if num > last or (cut and num == last and out_atoms(out, last, "C")):
            break
        if move is not None:
            xyz = move(np.array([[float(ln[30:38]), float(ln[38:46]), float(ln[46:54])]]))[0]
            ln = ln[:30] + f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}" + ln[54:]
        out.append(ln)
    return "\n".join(out)


def out_atoms(lines: list[str], num: int, atom: str) -> bool:
    """True if the PDB records already hold atom of residue num."""
    return any(int(ln[22:26]) == num and ln[12:16].strip() == atom for ln in lines if ln.startswith("ATOM"))


def file_cif(text: str, chain: Chain, k: int, move=None, cut: bool = True) -> tuple[str, list[str]]:
    """As file_pdb for an mmCIF file's atom_site loop (header kept). Returns the text and its columns."""
    lines = text.splitlines()
    start = next(i for i, ln in enumerate(lines) if ln.startswith("_atom_site."))
    cols, i = [], start
    while lines[i].startswith("_atom_site."):
        cols.append(lines[i].split(".", 1)[1].strip())
        i += 1
    ix = {c: cols.index(c) for c in ("auth_asym_id", "auth_seq_id", "pdbx_PDB_model_num", "Cartn_x", "Cartn_y", "Cartn_z")}
    out = ["loop_"] + [f"_atom_site.{c}" for c in cols]
    last, last_c = chain.auth[k - 1], False
    for ln in lines[i:]:
        t = ln.split()
        if not t or t[0] not in ("ATOM", "HETATM"):
            break
        if t[0] != "ATOM" or t[ix["auth_asym_id"]] != chain.chain or t[ix["pdbx_PDB_model_num"]] != "1":
            continue
        num = int(t[ix["auth_seq_id"]])
        if num < chain.auth[0]:
            continue
        if num > last or (cut and num == last and last_c):
            break
        last_c = num == last and t[cols.index("label_atom_id")] == "C"
        if move is not None:
            xyz = move(np.array([[float(t[ix[c]]) for c in ("Cartn_x", "Cartn_y", "Cartn_z")]]))[0]
            for c, v in zip(("Cartn_x", "Cartn_y", "Cartn_z"), xyz):
                t[ix[c]] = f"{v:.3f}"
            ln = " ".join(t)
        out.append(ln)
    return "\n".join(out), cols


def records(text: str) -> str:
    """The ATOM/HETATM lines of a text, trailing spaces removed, joined by newlines."""
    return "\n".join(ln for ln in strip(text) if re.match(r"(ATOM|HETATM)\s", ln))


def text_run(reply: str, truth: str) -> int:
    """How many characters of the reply's records match the true continuation's records exactly."""
    a, b = records(reply), records(truth)
    n = 0
    while n < min(len(a), len(b)) and a[n] == b[n]:
        n += 1
    return n
