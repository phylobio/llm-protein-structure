"""Docking: a dimer taken apart, chain B turned and moved away; the model finds the interface (level 1)
or puts B back, with four contact pairs given (level 2) or none (level 3).

Formats:
- pdb: ATOM records of both chains' backbones (N, CA, C, O); B is put back by writing its C-alpha
  records in the new position;
- scene: chain -> element -> residue. Each chain has a frame (centre = its C-alpha centroid, z and x
  = its first and second principal axes, written out); each element a frame within its chain's
  frame (as in structure_probe.scene); each residue its C-alpha in its element's frame. B is put
  back by writing a new row for it in the chains table;
- scene_bb: the scene's hierarchy with the PDB's content (N, CA, C, O of each residue, to 0.001 A);
  B is put back the same way.

Contacts: C-alpha pairs across the chains within 8 A.
"""

import random
import re

import numpy as np

from structure_probe import scene
from structure_probe.structure import random_pose

CONTACT = 8.0


def contacts(ca_a: np.ndarray, ca_b: np.ndarray) -> set[tuple[int, int]]:
    d = np.linalg.norm(ca_a[:, None] - ca_b[None], axis=-1)
    return {(int(i), int(j)) for i, j in zip(*np.where(d < CONTACT))}


def take_apart(xyz_a: np.ndarray, xyz_b: np.ndarray, seed: int, full: tuple[np.ndarray, np.ndarray] | None = None):
    """Both chains in a random frame; B also turned at random and moved so the two do not touch.
    Returns A, B as given to the model, and B where it belongs (in A's frame). With full = (all heavy
    atoms of A, of B), each (M, 3), those atoms are moved with their chains and returned too: A and B
    as given."""
    R, t = random_pose(seed)
    centre = xyz_a[:, 1].mean(0)
    a = (xyz_a - centre) @ R.T + t
    b_true = (xyz_b - centre) @ R.T + t
    R2, _ = random_pose(seed + 1)
    rng = np.random.default_rng(seed)
    d = rng.normal(size=3)
    d /= np.linalg.norm(d)
    rad = lambda x: np.sqrt(((x[:, 1] - x[:, 1].mean(0)) ** 2).sum(1).max())  # noqa: E731
    away = a[:, 1].mean(0) + d * (rad(a) + rad(b_true) + 15)
    b = (b_true - b_true[:, 1].mean(0)) @ R2.T + away
    if full is None:
        return a, b, b_true
    fa = (full[0] - centre) @ R.T + t
    fb = ((full[1] - centre) @ R.T + t - b_true[:, 1].mean(0)) @ R2.T + away
    return a, b, b_true, fa, fb


def hints(a: np.ndarray, b_true: np.ndarray, n: int, seed: int) -> list[tuple[int, int]]:
    """n contact pairs spread over the interface (residue indices)."""
    pairs = sorted(contacts(a[:, 1], b_true[:, 1]))
    rng = random.Random(seed)
    chosen = []
    for p in rng.sample(pairs, len(pairs)):
        if all(abs(p[0] - q[0]) >= 5 and abs(p[1] - q[1]) >= 5 for q in chosen):
            chosen.append(p)
        if len(chosen) == n:
            break
    return chosen


# --- writing ------------------------------------------------------------------------------------

def chain_frame(ca: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Centre and axes of a chain, signs fixed by the chain itself so the frame turns with it: z
    along the first principal axis, toward the last residue; x along the second, toward the first."""
    c = ca.mean(0)
    v = np.linalg.svd(ca - c)[2]
    z = v[0] if np.dot(v[0], ca[-1] - ca[0]) >= 0 else -v[0]
    x = v[1] if np.dot(v[1], ca[0] - c) >= 0 else -v[1]
    return c, np.stack([x, np.cross(z, x), z], 1)


def write_pdb(chains: list[tuple[str, list[str], np.ndarray]]) -> str:
    rows, serial = [], 1
    for cid, names, xyz in chains:
        for i in range(len(names)):
            for j, atom in enumerate(("N", "CA", "C", "O")):
                x, y, z = xyz[i, j]
                rows.append(f"ATOM  {serial:5d}  {atom:<3s} {names[i]:3s} {cid}{i + 1:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           {atom[0]}")
                serial += 1
        rows.append("TER")
    return "\n".join(rows)


def write_pdb_full(chains: list[tuple[str, list[str], list[list[tuple[str, str]]], np.ndarray]]) -> str:
    """ATOM records of all heavy atoms: per chain (id, residue names, each residue's (atom name,
    element) list, (M, 3) coordinates in that order)."""
    rows, serial = [], 1
    for cid, names, atoms, xyz in chains:
        k = 0
        for i, res in enumerate(atoms):
            for atom, el in res:
                x, y, z = xyz[k]
                col = atom if len(atom) == 4 else f" {atom:<3s}"
                rows.append(f"ATOM  {serial:5d} {col} {names[i]:3s} {cid}{i + 1:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {el:>2s}")
                serial += 1
                k += 1
        rows.append("TER")
    return "\n".join(rows)


def write_scene(chains: list[tuple[str, list[str], np.ndarray]], fmt: str = "scene") -> str:
    """fmt scene: C-alphas, centres to 0.1 A; scene_bb: N, CA, C, O to 0.001 A, axes to 4 decimals, each
    level written in the frame rebuilt from the values written above it (so the text gives PDB's coordinates)."""
    rows = ["chains (frame: centre, then unit z and x axes; elements are written in their chain's frame)",
            "id cx cy cz zx zy zz xx xy xz"]
    body = []
    for cid, names, xyz in chains:
        c, Rc = chain_frame(xyz[:, 1])
        if fmt == "scene_bb":
            c, z, x = c.round(3), Rc[:, 2].round(4), Rc[:, 0].round(4)
            Rc = scene.frame(np.zeros(3), z, x)
            rows.append(f"{cid} " + " ".join(f"{v:.3f}" for v in c) + " " + " ".join(f"{v:.4f}" for v in z) + " "
                        + " ".join(f"{v:.4f}" for v in x))
        else:
            rows.append(f"{cid} " + " ".join(f"{v:.1f}" for v in c) + " " + " ".join(f"{v:.3f}" for v in Rc[:, 2]) + " "
                        + " ".join(f"{v:.3f}" for v in Rc[:, 0]))
        local = (xyz - c) @ Rc  # the chain in its own frame
        text = scene.encode(local, names, fmt).splitlines()
        body.append(f"chain {cid}")
        body += text
    return "\n".join(rows + body)


def read_scene(text: str) -> dict[str, dict[int, np.ndarray]]:
    """{chain: {residue number: N, CA, C, O}} in absolute coordinates, from scene_bb text (tests)."""
    out = {}
    for m in re.finditer(r"^(\w+)((?:\s+\S+){9})\s*$", re.split(r"^chain \w+$", text, flags=re.M)[0], re.M):
        if m.group(1) == "id":
            continue
        v = np.array([float(x) for x in m.group(2).split()])
        R = scene.frame(np.zeros(3), v[3:6], v[6:9])
        local = scene.decode_scene(_chain_part(text, m.group(1)), backbone=True)
        out[m.group(1)] = {i: v[:3] + p @ R.T for i, p in local.items()}
    return out


def decode_scene_chain_pose(text: str, cid: str):
    """The (centre, rotation) of chain cid from the last chains-table row written for it."""
    num = scene.NUM
    found = None
    text = re.sub(r"[|,*`]", " ", text)  # a row written as a markdown table, or with commas or bold
    text = text.replace("\u2212", "-")  # typographic minus
    # the row may follow a label on the same line ("Chain B's new row: B 15.0 ..."), the id may carry
    # a note ("B (new row): 15.0 ..."), and a sentence may follow the row on its line ("... 0.244. This is")
    for m in re.finditer(rf"(?:^|[:\s]){cid}(?:\s*\([^)\n]*\))?\s*:?((?:\s+{num}){{9}})(?=\s*$|\s*\.?\s+[^\d\s.+-])",
                         text, re.M):
        found = [float(v) for v in m.group(1).split()]
    if not found:
        return None
    c, z, x = np.array(found[:3]), np.array(found[3:6]), np.array(found[6:9])
    if np.linalg.norm(z) == 0 or np.linalg.norm(x) == 0:
        return None
    return c, scene.frame(np.zeros(3), z, x)


def _chain_part(text_given: str, cid: str) -> str:
    part = text_given.split(f"chain {cid}\n", 1)[1]
    return re.split(r"^chain \w+$", part, flags=re.M)[0]


def chain_local(text_given: str, cid: str) -> dict[int, np.ndarray]:
    """Chain cid's C-alphas in its own frame, read from the scene or scene_bb text given to the model."""
    return scene.decode_scene(_chain_part(text_given, cid))


# --- prompts ------------------------------------------------------------------------------------

DESCRIBE = {
    "pdb": "PDB format (ATOM records of the backbone atoms; chain A, then chain B)",
    "pdb_full": "PDB format (ATOM records of all heavy atoms; chain A, then chain B)",
    "scene": ("a scene written from the whole to its parts (angstroms): a chains table (each chain's frame: its C-alpha "
              "centre, then unit z and x axes; y = z x x); then, for each chain, its elements (helix H, strand E, loop L) "
              "with centre, z and x axes in the chain's frame; then each element's residues with their C-alpha in that "
              "element's frame"),
    "scene_bb": ("a scene written from the whole to its parts (angstroms): a chains table (each chain's frame: its C-alpha "
                 "centre, then unit z and x axes; y = z x x); then, for each chain, its elements (helix H, strand E, loop L) "
                 "with centre, z and x axes in the chain's frame; then each element's residues with their backbone atoms "
                 "N, CA, C and O (x y z of each, in that order) in that element's frame"),
}
PLACE = {
    "pdb": "Then write chain B's C-alpha ATOM records in its new position (same residue numbers, chain B, PDB columns); "
           "chain A stays where it is.",
    "scene": "Then write chain B's new row of the chains table (id, centre, z axis, x axis); chain A and everything "
             "inside chain B stay as they are.",
}
PLACE["scene_bb"] = PLACE["scene"]


def prompt(text: str, fmt: str, level: int, given: list[tuple[int, int]] | None = None) -> str:
    """fmt with the _pose suffix: the base format's input, the rigid move R, t as the output; with
    _hint after it as well, one more sentence asking for a plausible interface (HINT_SENTENCE)."""
    extra, fmt = (" " + HINT_SENTENCE if fmt.endswith(HINT) else ""), fmt.removesuffix(HINT)
    pose, fmt = fmt.endswith(POSE), fmt.removesuffix(POSE)
    head = (f"Below are the two chains of a protein complex in {DESCRIBE[fmt]}. Chain B has been moved away from its place "
            "and turned. Do not use any tools.")
    if level == 1:
        task = ("Which residues of each chain touch the other chain in the complex (C-alpha within 8 angstroms of a C-alpha "
                'of the other chain)? Reply with one JSON object and nothing else: {"A": [residue numbers], "B": [residue numbers]}.')
    else:
        clue = ("" if level == 3 else " In the complex these C-alpha pairs are within 8 angstroms of each other: "
                + "; ".join(f"A {i + 1} and B {j + 1}" for i, j in given) + ".")
        task = (f"Put chain B back where it belongs against chain A, as in the complex.{clue}{extra} Give your best guess even if you "
                f"are uncertain. {PLACE_POSE if pose else PLACE[fmt]}")
    return f"{head} {task}\n\n{text}"


# --- USD and Blender versions (chain -> element -> residue) ---------------------------------------

BLENDER_HELPERS = """import bpy, math

def chain(name, location, rotation):
    \"\"\"An empty object for one chain: location in angstroms, rotation as XYZ Euler angles in degrees.\"\"\"
    obj = bpy.data.objects.new(name, None)
    obj.location, obj.rotation_mode = location, "XYZ"
    obj.rotation_euler = [math.radians(a) for a in rotation]
    bpy.context.scene.collection.objects.link(obj)
    return obj

def element(name, kind, first, last, location, rotation, parent):
    \"\"\"An empty object for one element, placed in its chain's frame.\"\"\"
    obj = bpy.data.objects.new(name, None)
    obj.location, obj.rotation_mode = location, "XYZ"
    obj.rotation_euler = [math.radians(a) for a in rotation]
    obj["kind"], obj["first"], obj["last"] = kind, first, last
    bpy.context.scene.collection.objects.link(obj)
    obj.parent = bpy.data.objects[parent]
    return obj

def residues(name, cas):
    \"\"\"C-alphas of the element `name`, as (residue number, (x, y, z)) in the element's own frame.\"\"\"
    mesh = bpy.data.meshes.new(name + "_CA")
    mesh.from_pydata([xyz for _, xyz in cas], [], [])
    obj = bpy.data.objects.new(name + "_CA", mesh)
    bpy.context.scene.collection.objects.link(obj)
    obj.parent = bpy.data.objects[name]
"""


def write_usd(chains: list[tuple[str, list[str], np.ndarray]]) -> str:
    kind = {"H": "helix", "E": "strand", "L": "loop"}
    rows = ["#usda 1.0", "", 'def Xform "Complex"', "{"]
    for cid, names, xyz in chains:
        c, Rc = chain_frame(xyz[:, 1])
        e = scene.euler_xyz(Rc)
        local = (xyz - c) @ Rc
        els, centres, axes, Rs = scene.layout(local)
        rows += [f'    def Xform "{cid}"', "    {", f"        double3 xformOp:translate = ({c[0]:.2f}, {c[1]:.2f}, {c[2]:.2f})",
                 f"        float3 xformOp:rotateXYZ = ({e[0]:.2f}, {e[1]:.2f}, {e[2]:.2f})",
                 '        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateXYZ"]']
        for k, (s, t, ty) in enumerate(els):
            ek = scene.euler_xyz(Rs[k])
            pts = ", ".join(f"({x:.1f}, {y:.1f}, {z:.1f})" for x, y, z in (local[s:t + 1, 1] - centres[k]) @ Rs[k])
            ids = ", ".join(str(i + 1) for i in range(s, t + 1))
            rows += [f'        def Xform "{cid}_S{k + 1}"', "        {", f'            custom string kind = "{kind[ty]}"',
                     f"            double3 xformOp:translate = ({centres[k][0]:.1f}, {centres[k][1]:.1f}, {centres[k][2]:.1f})",
                     f"            float3 xformOp:rotateXYZ = ({ek[0]:.1f}, {ek[1]:.1f}, {ek[2]:.1f})",
                     '            uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateXYZ"]',
                     '            def Points "CA"', "            {", f"                int[] residues = [{ids}]",
                     f"                point3f[] points = [{pts}]", "            }", "        }"]
        rows.append("    }")
    return "\n".join(rows + ["}"])


def write_blender(chains: list[tuple[str, list[str], np.ndarray]]) -> str:
    kind = {"H": "helix", "E": "strand", "L": "loop"}
    rows, res_rows = [], []
    for cid, names, xyz in chains:
        c, Rc = chain_frame(xyz[:, 1])
        e = scene.euler_xyz(Rc)
        rows.append(f'chain("{cid}", location=({c[0]:.2f}, {c[1]:.2f}, {c[2]:.2f}), rotation=({e[0]:.2f}, {e[1]:.2f}, {e[2]:.2f}))')
        local = (xyz - c) @ Rc
        els, centres, axes, Rs = scene.layout(local)
        for k, (s, t, ty) in enumerate(els):
            ek = scene.euler_xyz(Rs[k])
            rows.append(f'element("{cid}_S{k + 1}", "{kind[ty]}", {s + 1}, {t + 1}, location=({centres[k][0]:.1f}, {centres[k][1]:.1f}, '
                        f'{centres[k][2]:.1f}), rotation=({ek[0]:.1f}, {ek[1]:.1f}, {ek[2]:.1f}), parent="{cid}")')
            pts = ", ".join(f"({i + 1}, ({x:.1f}, {y:.1f}, {z:.1f}))" for i, (x, y, z)
                            in zip(range(s, t + 1), (local[s:t + 1, 1] - centres[k]) @ Rs[k]))
            res_rows.append(f'residues("{cid}_S{k + 1}", [{pts}])')
    return "\n".join(rows + res_rows)


WRITE = {"pdb": write_pdb, "scene": write_scene, "scene_bb": lambda chains: write_scene(chains, "scene_bb"), "usd_tree": write_usd, "blender": write_blender}
DESCRIBE.update({
    "usd_tree": ("a USD stage (usda text) written from the whole to its parts (angstroms): one Xform per chain, one Xform per "
                 "element inside it, the element's C-alphas in a Points prim. Rotations are XYZ Euler angles in degrees, applied "
                 "about X first, then Y, then Z"),
    "blender": ("a Blender Python script written from the whole to its parts (angstroms), using the helpers below (already "
                "defined): chain(), element() placed in its chain's frame, residues() in the element's frame. Rotations are "
                "XYZ Euler angles in degrees, applied about X first, then Y, then Z.\n\n" + BLENDER_HELPERS),
})
PLACE_POSE = ("Chain B moves as a rigid body: each of its atoms goes from x (its position as given, in the scene's own "
              "coordinates) to R x + t, with R a 3x3 rotation matrix and t a translation in angstroms. Then write R (rows) "
              'and t as one JSON object: {"R": [[r11, r12, r13], [r21, r22, r23], [r31, r32, r33]], "t": [t1, t2, t3]}; '
              "chain A stays where it is.")
POSE = "_pose"  # suffix: the format's input, the same rigid-move output for every format
HINT = "_hint"  # suffix after _pose: the same prompt with HINT_SENTENCE after the contacts
HINT_SENTENCE = ("The contacts are a hint, not the whole answer: use everything you know about this complex, keep chain B "
                 "from clashing with chain A, and choose the orientation that makes the best interface.")
PLACE.update({
    "usd_tree": "Then write chain B's new xformOp:translate and xformOp:rotateXYZ lines; chain A and everything inside chain B stay as they are.",
    "blender": 'Then write chain B\'s new chain("B", location=(...), rotation=(...)) call; chain A and everything inside chain B stay as they are.',
})


def placed_b(reply: str, fmt: str, b_given: np.ndarray) -> np.ndarray | None:
    """Chain B's C-alphas where the model put them (None if no placement could be read). The
    hierarchical formats give a new pose of B's chain frame; B's shape inside it is the one given."""
    import ast

    reply = reply.replace("\u2212", "-")  # typographic minus, as some replies write it
    fmt = fmt.removesuffix(HINT)  # the hint variant asks for the same output

    if fmt == "pdb":
        got = {}
        for ln in scene.strip_fences(reply).splitlines():
            t = ln.split()
            if len(t) >= 9 and t[0] == "ATOM" and t[2] == "CA" and ("B" in t[4:5] or ln[21:22] == "B"):
                k = next((i for i in range(3, len(t) - 2) if all("." in t[j] for j in (i, i + 1, i + 2))), None)
                if k is not None:
                    try:
                        got.setdefault(int(re.sub(r"^[A-Za-z]+", "", t[k - 1])), np.array([float(v) for v in t[k:k + 3]]))
                    except ValueError:
                        pass
        if len(got) < len(b_given) // 2:
            return None
        return np.array([got.get(i + 1, np.full(3, np.nan)) for i in range(len(b_given))])
    if fmt.endswith(POSE):
        return _rigid(reply, b_given[:, 1])
    c0, R0 = chain_frame(b_given[:, 1])
    local = (b_given[:, 1] - c0) @ R0
    if fmt in ("scene", "scene_bb"):  # the same answer: chain B's row of the chains table
        pose = decode_scene_chain_pose(reply, "B")
    elif fmt == "usd_tree":
        t = re.findall(rf"xformOp:translate\s*=\s*\(\s*({scene.NUM})\s*,\s*({scene.NUM})\s*,\s*({scene.NUM})\s*\)", reply)
        r = re.findall(rf"xformOp:rotateXYZ\s*=\s*\(\s*({scene.NUM})\s*,\s*({scene.NUM})\s*,\s*({scene.NUM})\s*\)", reply)
        pose = (np.array([float(v) for v in t[0]]), scene.rot_xyz([float(v) for v in r[0]])) if t and r else None
    else:
        pose = None
        # where no line holds the call alone, it may sit inside prose or markdown ("**Answer:** `chain("B", ...)`")
        inline = "\n".join(re.findall(r'chain\((?:[^()\n]|\([^()\n]*\))*\)', reply))
        for text in (reply, inline):
            for call in scene._calls(text, "chain"):
                try:
                    if ast.literal_eval(call.args[0]) == "B":
                        kw = {k.arg: ast.literal_eval(k.value) for k in call.keywords}
                        pose = (np.array(kw["location"], float), scene.rot_xyz(kw["rotation"]))
                except (ValueError, KeyError, IndexError, TypeError, SyntaxError):
                    continue
            if pose is not None:
                break
    if pose is None:
        return None
    c, R = pose
    return c + local @ R.T


def _rigid(reply: str, ca: np.ndarray) -> np.ndarray | None:
    """R x + t from the last JSON object in the reply with R and t; R is taken to the nearest
    rotation (as the scene decoder makes its axes orthonormal)."""
    import json

    for m in reversed(list(re.finditer(r"\{[^{}]*\[\s*\[.*?\]\s*\][^{}]*\}", reply, re.S))):
        try:
            got = json.loads(m.group(0))
            R, t = np.array(got["R"], float).reshape(3, 3), np.array(got["t"], float).reshape(3)
        except (ValueError, KeyError, TypeError):
            continue
        U, _, Vt = np.linalg.svd(R)
        R = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt
        return ca @ R.T + t
    return None


def dockq(a_ca: np.ndarray, b_pred: np.ndarray, b_true: np.ndarray) -> dict:
    """C-alpha versions of DockQ's parts: fnat (native contacts kept), irms (interface residues of
    B), lrms (all of B; A is fixed, so no superposition), clashes (B C-alphas within 3 A of A's)."""
    ok = ~np.isnan(b_pred).any(1)
    native = contacts(a_ca, b_true)
    pred = contacts(a_ca, np.where(ok[:, None], b_pred, 1e9))
    fnat = len(native & pred) / len(native)
    iface = sorted({j for _, j in native})
    irms = float(np.sqrt(np.nanmean(((b_pred[iface] - b_true[iface]) ** 2).sum(1))))
    lrms = float(np.sqrt(np.nanmean(((b_pred - b_true) ** 2).sum(1))))
    clashes = int((np.linalg.norm(a_ca[:, None] - b_pred[ok][None], axis=-1) < 3).sum())
    score = (fnat + 1 / (1 + (irms / 1.5) ** 2) + 1 / (1 + (lrms / 8.5) ** 2)) / 3
    return {"fnat": fnat, "irms": irms, "lrms": lrms, "clashes": clashes, "dockq": score}


def read_chains(path: str) -> list[tuple[str, list[str], np.ndarray]]:
    """(chain name, residue names, (L, 4, 3) backbone) of each protein chain, residues with N, CA, C, O."""
    import gemmi

    from structure_probe.structure import THREE

    st = gemmi.read_structure(path)
    out = []
    for ch in st[0]:
        res = [r for r in ch.get_polymer() if r.name in THREE and all(r.find_atom(a, "*") for a in ("N", "CA", "C", "O"))]
        if res:
            out.append((ch.name, [r.name for r in res],
                        np.array([[r.find_atom(a, "*").pos.tolist() for a in ("N", "CA", "C", "O")] for r in res])))
    return out


def read_chains_full(path: str) -> list[tuple[str, list[str], list[list[tuple[str, str]]], np.ndarray]]:
    """As read_chains (the same residues), with every heavy atom of each residue: (chain name, residue
    names, each residue's (atom name, element) list, (M, 3) coordinates). Hydrogens are dropped; of an
    atom with alternate locations, the first (the one read_chains takes)."""
    import gemmi

    from structure_probe.structure import THREE

    st = gemmi.read_structure(path)
    out = []
    for ch in st[0]:
        res = [r for r in ch.get_polymer() if r.name in THREE and all(r.find_atom(a, "*") for a in ("N", "CA", "C", "O"))]
        if not res:
            continue
        atoms, xyz = [], []
        for r in res:
            seen, kept = set(), []
            for at in r:
                if at.is_hydrogen() or at.name in seen:
                    continue
                seen.add(at.name)
                kept.append((at.name, at.element.name.upper()))
                xyz.append(at.pos.tolist())
            atoms.append(kept)
        out.append((ch.name, [r.name for r in res], atoms, np.array(xyz)))
    return out


def backbone_rows(atoms: list[list[tuple[str, str]]]) -> np.ndarray:
    """Row of each residue's N, CA, C, O in the full-atom coordinates: (L, 4)."""
    rows, k = [], 0
    for res in atoms:
        names = [a for a, _ in res]
        rows.append([k + names.index(a) for a in ("N", "CA", "C", "O")])
        k += len(res)
    return np.array(rows)


def take_apart_full(xyz_a, atoms_a, full_a, xyz_b, atoms_b, full_b, seed: int):
    """take_apart with every heavy atom moved with its chain: A, B as given, B where it belongs (backbones,
    as take_apart returns them), and A, B as given with all heavy atoms, whose backbone atoms are those
    backbones exactly."""
    a, b, b_true, fa, fb = take_apart(xyz_a, xyz_b, seed, full=(full_a, full_b))
    for at, f, x in ((atoms_a, fa, a), (atoms_b, fb, b)):
        rows = backbone_rows(at)
        assert np.abs(f[rows] - x).max() < 1e-6
        f[rows] = x
    return a, b, b_true, fa, fb
