"""Five ways to write a protein's C-alpha trace, from flat to whole-to-parts, with an encoder (from
a true structure, for tests) and a decoder (from a model's text, for scoring) for each.

- pdb: PDB ATOM records of the backbone (N, CA, C, O), residue by residue (flat);
- usd_flat: a USD stage with one Points prim of world C-alphas (flat);
- scene: the whole first, then the parts: elements (helix H, strand E, loop L from DSSP) with
  centre and axis, then each residue's C-alpha in its element's frame;
- scene_bb: the same hierarchy with PDB's content: each residue's N, CA, C, O in its element's frame
  to 0.001 A (centres to 0.001 A, axes to 4 decimals; rows written in the frame rebuilt from them);
- usd_tree: the same hierarchy as a USD stage: one Xform per element (translate + rotateXYZ in
  degrees), a Points prim under it in the element's frame;
- blender: the same as a Blender Python script built from two helpers, element() and residues().

Element frame: origin = the element's C-alpha centre; z = its axis (first principal direction,
pointing from its first to its last residue); x = toward the next element's centre (the previous
one's for the last element), made perpendicular to z; y = z x x. The scene format writes z and x
out, so the frame is the element's own: a rigid move of some elements changes only their rows.
Rotations in usd_tree and blender are XYZ Euler angles in degrees, applied X first, then Y, then
Z (world = translate + Rz Ry Rx local), as in both programs.

The blender decoder parses the script and evaluates only literal arguments of element() and
residues(); it never runs the text.
"""

import ast
import re

import numpy as np

from structure_probe.structure import THREE

FORMATS = ("pdb", "usd_flat", "scene", "usd_tree", "blender")


# --- elements and frames ------------------------------------------------------------------------

def elements(xyz: np.ndarray) -> list[tuple[int, int, str]]:
    """(first index, last index, H/E/L): DSSP runs, helices of 4+ and strands of 3+, a single loop
    residue between two runs of the same type joined into them, the rest loops."""
    import pydssp

    ss = list(pydssp.assign(xyz[:, :4].astype(np.float32), out_type="c3"))
    ss = ["L" if s == "-" else s for s in ss]
    for i in range(1, len(ss) - 1):  # a bulge or kink of one residue does not break the element
        if ss[i] == "L" and ss[i - 1] == ss[i + 1] != "L":
            ss[i] = ss[i - 1]
    runs, start = [], 0
    for i in range(1, len(ss) + 1):
        if i == len(ss) or ss[i] != ss[start]:
            runs.append([start, i - 1, ss[start]])
            start = i
    for r in runs:
        if (r[2] == "H" and r[1] - r[0] + 1 < 4) or (r[2] == "E" and r[1] - r[0] + 1 < 3):
            r[2] = "L"
    merged = []
    for r in runs:
        if merged and merged[-1][2] == r[2] == "L":
            merged[-1][1] = r[1]
        else:
            merged.append(r)
    return [tuple(r) for r in merged]


def axis_of(pts: np.ndarray) -> np.ndarray:
    if len(pts) >= 3:
        a = np.linalg.svd(pts - pts.mean(0))[2][0]
    elif len(pts) == 2:
        a = pts[1] - pts[0]
    else:
        return np.array([0.0, 0.0, 1.0])
    a = a / np.linalg.norm(a)
    return a if np.dot(a, pts[-1] - pts[0]) >= 0 else -a


def frame(centre: np.ndarray, axis: np.ndarray, toward: np.ndarray) -> np.ndarray:
    """Rotation matrix (columns x, y, z) of an element's frame."""
    z = axis / np.linalg.norm(axis)
    x = toward - centre
    x = x - np.dot(x, z) * z
    if np.linalg.norm(x) < 1e-6:  # degenerate: any perpendicular
        x = np.cross(z, [1.0, 0, 0]) if abs(z[0]) < 0.9 else np.cross(z, [0, 1.0, 0])
    x = x / np.linalg.norm(x)
    return np.stack([x, np.cross(z, x), z], 1)


def frames(centres: list, axes: list) -> list[np.ndarray]:
    out = []
    for k in range(len(centres)):
        toward = centres[k + 1] if k + 1 < len(centres) else centres[k - 1] if k else centres[k] + np.array([1.0, 0, 0])
        out.append(frame(np.asarray(centres[k]), np.asarray(axes[k]), np.asarray(toward)))
    return out


def euler_xyz(R: np.ndarray) -> np.ndarray:
    """XYZ Euler angles (degrees) with R = Rz Ry Rx."""
    sy = -R[2, 0]
    y = np.arcsin(np.clip(sy, -1, 1))
    if abs(sy) < 0.99999:
        x, z = np.arctan2(R[2, 1], R[2, 2]), np.arctan2(R[1, 0], R[0, 0])
    else:  # gimbal lock
        x, z = np.arctan2(-R[1, 2], R[1, 1]), 0.0
    return np.degrees([x, y, z])


def rot_xyz(deg) -> np.ndarray:
    x, y, z = np.radians(deg)
    Rx = np.array([[1, 0, 0], [0, np.cos(x), -np.sin(x)], [0, np.sin(x), np.cos(x)]])
    Ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    Rz = np.array([[np.cos(z), -np.sin(z), 0], [np.sin(z), np.cos(z), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


# --- encoders (true structure -> text) ------------------------------------------------------------

def layout(xyz: np.ndarray):
    els = elements(xyz)
    ca = xyz[:, 1]
    centres = [ca[i:j + 1].mean(0) for i, j, _ in els]
    axes = [axis_of(ca[i:j + 1]) for i, j, _ in els]
    return els, centres, axes, frames(centres, axes)


def encode(xyz: np.ndarray, names: list[str], fmt: str) -> str:
    L, ca = len(names), xyz[:, 1]
    aa = [THREE[n] for n in names]
    if fmt == "pdb":
        rows, serial = [], 1
        for i in range(L):
            for j, atom in enumerate(("N", "CA", "C", "O")):
                x, y, z = xyz[i, j]
                rows.append(f"ATOM  {serial:5d}  {atom:<3s} {names[i]:3s} A{i + 1:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           {atom[0]}")
                serial += 1
        return "\n".join(rows)
    if fmt == "usd_flat":
        pts = ", ".join(f"({x:.1f}, {y:.1f}, {z:.1f})" for x, y, z in ca)
        ids = ", ".join(str(i + 1) for i in range(L))
        return ('#usda 1.0\n\ndef Xform "Protein"\n{\n    def Points "CA"\n    {\n'
                f"        int[] residues = [{ids}]\n        point3f[] points = [{pts}]\n    }}\n}}")
    els, centres, axes, Rs = layout(xyz)
    local = [[(i, Rs[k].T @ (ca[i] - centres[k])) for i in range(s, e + 1)] for k, (s, e, _) in enumerate(els)]
    kind = {"H": "helix", "E": "strand", "L": "loop"}
    if fmt == "scene":
        rows = ["elements", "id type first last cx cy cz zx zy zz xx xy xz"]
        for k, (s, e, t) in enumerate(els):
            rows.append(f"S{k + 1} {t} {s + 1} {e + 1} " + " ".join(f"{v:.1f}" for v in centres[k]) + " "
                        + " ".join(f"{v:.2f}" for v in axes[k]) + " " + " ".join(f"{v:.2f}" for v in Rs[k][:, 0]))
        rows.append("residues (C-alpha in its element's frame)")
        for k, res in enumerate(local):
            rows.append(f"S{k + 1}")
            rows += [f"{i + 1} {aa[i]} " + " ".join(f"{v:.1f}" for v in p) for i, p in res]
        return "\n".join(rows)
    if fmt == "scene_bb":  # the same hierarchy, each residue's N, CA, C, O, to PDB's 0.001 A
        rows = ["elements", "id type first last cx cy cz zx zy zz xx xy xz"]
        body = ["residues (N, CA, C, O in its element's frame)"]
        for k, (s, e, t) in enumerate(els):
            c, z, x = centres[k].round(3), axes[k].round(4), Rs[k][:, 0].round(4)
            R = frame(np.zeros(3), z, x)  # the frame a reader rebuilds from the written values
            rows.append(f"S{k + 1} {t} {s + 1} {e + 1} " + " ".join(f"{v:.3f}" for v in c) + " "
                        + " ".join(f"{v:.4f}" for v in z) + " " + " ".join(f"{v:.4f}" for v in x))
            body.append(f"S{k + 1}")
            body += [f"{i + 1} {aa[i]} " + " ".join(f"{v:.3f}" for v in ((xyz[i] - c) @ R).ravel()) for i in range(s, e + 1)]
        return "\n".join(rows + body)
    if fmt == "usd_tree":
        rows = ["#usda 1.0", "", 'def Xform "Protein"', "{"]
        for k, (s, e, t) in enumerate(els):
            ex = euler_xyz(Rs[k])
            pts = ", ".join(f"({x:.1f}, {y:.1f}, {z:.1f})" for _, (x, y, z) in local[k])
            ids = ", ".join(str(i + 1) for i, _ in local[k])
            rows += [f'    def Xform "S{k + 1}"', "    {", f'        custom string kind = "{kind[t]}"',
                     f"        double3 xformOp:translate = ({centres[k][0]:.1f}, {centres[k][1]:.1f}, {centres[k][2]:.1f})",
                     f"        float3 xformOp:rotateXYZ = ({ex[0]:.1f}, {ex[1]:.1f}, {ex[2]:.1f})",
                     '        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateXYZ"]',
                     '        def Points "CA"', "        {", f"            int[] residues = [{ids}]",
                     f"            point3f[] points = [{pts}]", "        }", "    }"]
        return "\n".join(rows + ["}"])
    if fmt == "blender":
        rows = []
        for k, (s, e, t) in enumerate(els):
            ex = euler_xyz(Rs[k])
            rows.append(f'element("S{k + 1}", "{kind[t]}", {s + 1}, {e + 1}, location=({centres[k][0]:.1f}, {centres[k][1]:.1f}, '
                        f"{centres[k][2]:.1f}), rotation=({ex[0]:.1f}, {ex[1]:.1f}, {ex[2]:.1f}))")
        for k, res in enumerate(local):
            pts = ", ".join(f"({i + 1}, ({x:.1f}, {y:.1f}, {z:.1f}))" for i, (x, y, z) in res)
            rows.append(f'residues("S{k + 1}", [{pts}])')
        return "\n".join(rows)
    raise ValueError(fmt)


# The helpers a blender text calls; shown to the model in the prompt, and used to check the decoder
# against Blender itself (tests).
BLENDER_HELPERS = """import bpy, math

def element(name, kind, first, last, location, rotation):
    \"\"\"An empty object for one element: location in angstroms, rotation as XYZ Euler angles in degrees.\"\"\"
    obj = bpy.data.objects.new(name, None)
    obj.location = location
    obj.rotation_mode = "XYZ"
    obj.rotation_euler = [math.radians(a) for a in rotation]
    obj["kind"], obj["first"], obj["last"] = kind, first, last
    bpy.context.scene.collection.objects.link(obj)
    return obj

def residues(name, cas):
    \"\"\"C-alphas of the element `name`, as (residue number, (x, y, z)) in the element's own frame.\"\"\"
    parent = bpy.data.objects[name]
    mesh = bpy.data.meshes.new(name + "_CA")
    mesh.from_pydata([xyz for _, xyz in cas], [], [])
    mesh.attributes.new("residue", "INT", "POINT").data.foreach_set("value", [i for i, _ in cas])
    obj = bpy.data.objects.new(name + "_CA", mesh)
    bpy.context.scene.collection.objects.link(obj)
    obj.parent = parent
"""


# --- decoders (model text -> {residue number: C-alpha}) ------------------------------------------

NUM = r"-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?"


def strip_fences(text: str) -> str:
    return "\n".join(ln for ln in text.splitlines() if not ln.strip().startswith("```"))


def decode_pdb(text: str) -> dict[int, np.ndarray]:
    """C-alphas from ATOM records, read by whitespace-separated fields (models do not always keep the
    fixed columns): atom name third, then the residue number as the last integer before x y z."""
    out = {}
    for ln in strip_fences(text).splitlines():
        t = ln.split()
        if len(t) < 7 or t[0] not in ("ATOM", "HETATM") or t[2] != "CA":
            continue
        k = next((i for i in range(3, len(t) - 2) if all("." in t[j] for j in (i, i + 1, i + 2))), None)
        if k is None:
            continue
        try:
            xyz = np.array([float(t[k]), float(t[k + 1]), float(t[k + 2])])
            num = int(re.sub(r"^[A-Za-z]+", "", t[k - 1]))  # "A137" or "137"
        except ValueError:
            continue
        out.setdefault(num, xyz)
    return out


def decode_usd(text: str) -> dict[int, np.ndarray]:
    """World C-alphas of every Points prim with a `residues` attribute (usd-core composes the transforms)."""
    from pxr import Sdf, Usd, UsdGeom

    body = strip_fences(text)
    body = body[body.find("#usda"):] if "#usda" in body else "#usda 1.0\n" + body
    layer = Sdf.Layer.CreateAnonymous(".usda")
    try:
        if not layer.ImportFromString(body):
            return {}
    except Exception:  # not USD (a refusal, or text that does not parse)
        return {}
    stage = Usd.Stage.Open(layer)
    out = {}
    for prim in stage.Traverse():
        if prim.GetTypeName() != "Points" or not prim.HasAttribute("residues"):
            continue
        ids = prim.GetAttribute("residues").Get() or []
        pts = UsdGeom.Points(prim).GetPointsAttr().Get() or []
        M = np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
        for i, p in zip(ids, pts):
            w = np.array([p[0], p[1], p[2], 1.0]) @ M  # USD matrices act on row vectors
            out.setdefault(int(i), w[:3])
    return out


def _calls(text: str, name: str) -> list[ast.Call]:
    try:
        tree = ast.parse(strip_fences(text))
    except SyntaxError:  # keep the lines that parse
        tree = ast.Module(body=[], type_ignores=[])
        for ln in strip_fences(text).splitlines():
            try:
                tree.body += ast.parse(ln.strip()).body
            except SyntaxError:
                continue
    return [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "id", None) == name]


def decode_blender(text: str) -> dict[int, np.ndarray]:
    pose = {}
    for c in _calls(text, "element"):
        try:
            args = [ast.literal_eval(a) for a in c.args]
            kw = {k.arg: ast.literal_eval(k.value) for k in c.keywords}
            pose[args[0]] = (np.array(kw.get("location", (0, 0, 0)), float), rot_xyz(kw.get("rotation", (0, 0, 0))))
        except (ValueError, IndexError, TypeError, SyntaxError):
            continue
    out = {}
    for c in _calls(text, "residues"):
        try:
            name, pts = ast.literal_eval(c.args[0]), ast.literal_eval(c.args[1])
        except (ValueError, IndexError, TypeError, SyntaxError):
            continue
        if name not in pose:
            continue
        t, R = pose[name]
        for i, p in pts:
            out.setdefault(int(i), t + R @ np.array(p, float))
    return out


def decode_scene(text: str, backbone: bool = False) -> dict[int, np.ndarray]:
    """{residue number: C-alpha} from scene or scene_bb text (scene_bb rows: N, CA, C, O); backbone=True
    with scene_bb: {residue number: (4, 3) N, CA, C, O}."""
    lines = [ln.strip() for ln in strip_fences(text).splitlines() if ln.strip()]
    order, centre, axis, xdir = [], {}, {}, {}
    for ln in lines:
        m = re.match(rf"^(S\d+)\s+([HEL])\s+(\d+)\s+(\d+)((?:\s+{NUM}){{6}})((?:\s+{NUM}){{3}})?\s*$", ln)
        if m:
            v = [float(x) for x in m.group(5).split()]
            order.append(m.group(1))
            centre[m.group(1)], axis[m.group(1)] = np.array(v[:3]), np.array(v[3:])
            if m.group(6):
                xdir[m.group(1)] = np.array([float(x) for x in m.group(6).split()])
    if not order:
        return {}
    zs = [axis[s] if np.linalg.norm(axis[s]) > 0 else np.array([0, 0, 1.0]) for s in order]
    Rs = dict(zip(order, frames([centre[s] for s in order], zs)))  # x toward the neighbour (no x written)
    for s, z in zip(order, zs):
        if s in xdir and np.linalg.norm(xdir[s]) > 0:  # x written: the element's own frame
            Rs[s] = frame(np.zeros(3), z, xdir[s])
    out, cur = {}, None
    for ln in lines:
        if re.match(r"^S\d+$", ln):
            cur = ln if ln in Rs else None
            continue
        m = re.match(rf"^(\d+)\s+[A-Z]((?:\s+{NUM}){{3}}|(?:\s+{NUM}){{12}})\s*$", ln)
        if m and cur:
            v = np.array([float(x) for x in m.group(2).split()]).reshape(-1, 3)
            p = centre[cur] + v @ Rs[cur].T
            out.setdefault(int(m.group(1)), p if backbone else p[1 if len(p) == 4 else 0])
    return out


def decode(text: str, fmt: str) -> dict[int, np.ndarray]:
    return {"pdb": decode_pdb, "usd_flat": decode_usd, "usd_tree": decode_usd, "blender": decode_blender,
            "scene": decode_scene, "scene_bb": decode_scene}[fmt](text)
