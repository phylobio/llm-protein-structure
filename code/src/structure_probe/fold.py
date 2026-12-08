"""Fold from sequence: the model writes a whole structure in one of scene.FORMATS, given only the
sequence and the format's rules (placeholders only, no example structure)."""

from structure_probe import scene

FRAME = ("Each element has its own frame: origin = the element's C-alpha centre; z = its axis (along the element, "
         "from its first residue toward its last); x = toward the centre of the next element (of the previous one "
         "for the last element), made perpendicular to z; y = z x x.")
ELEMENTS = "Elements are consecutive stretches of the chain: helices (H), strands (E) and the loops (L) between them; together they cover every residue once, in order."
ROT = "Rotations are XYZ Euler angles in degrees, applied about X first, then Y, then Z, to the element's own coordinates."

SPEC = {
    "pdb": ("PDB format: ATOM records of the backbone atoms N, CA, C and O of every residue, one atom per line, chain A, "
            "residues numbered from 1, in the standard fixed columns:\n"
            "ATOM  <serial> <atom> <residue> A<number>    <x> <y> <z>  1.00  0.00           <element>"),
    "usd_flat": ("a USD stage (usda text) holding the C-alpha of every residue, in angstroms:\n"
                 "#usda 1.0\n\ndef Xform \"Protein\"\n{\n    def Points \"CA\"\n    {\n"
                 "        int[] residues = [1, 2, ..., <N>]\n        point3f[] points = [(<x1>, <y1>, <z1>), (<x2>, <y2>, <z2>), ...]\n    }\n}"),
    "scene": (f"a scene written from the whole to its parts (angstroms). {ELEMENTS} Each element has its own frame: "
              "origin = its C-alpha centre; z = its axis (along the element, from its first residue toward its last); x = a "
              "unit vector perpendicular to z (written out); y = z x x. Write first the elements table, then each element's "
              "residues with their C-alpha in that element's frame:\n"
              "elements\nid type first last cx cy cz zx zy zz xx xy xz\nS1 <H|E|L> <first> <last> <centre x y z> <unit z axis> <unit x axis>\n...\n"
              "residues (C-alpha in its element's frame)\nS1\n<number> <one-letter amino acid> <x> <y> <z>\n...\nS2\n..."),
    "usd_tree": (f"a USD stage (usda text) written from the whole to its parts (angstroms): one Xform per element, its "
                 f"C-alphas in a Points prim under it, in the element's own frame. {ELEMENTS} {FRAME} {ROT} Write all "
                 "the elements in chain order:\n"
                 "#usda 1.0\n\ndef Xform \"Protein\"\n{\n    def Xform \"S1\"\n    {\n        custom string kind = \"<helix|strand|loop>\"\n"
                 "        double3 xformOp:translate = (<centre x>, <y>, <z>)\n        float3 xformOp:rotateXYZ = (<rx>, <ry>, <rz>)\n"
                 "        uniform token[] xformOpOrder = [\"xformOp:translate\", \"xformOp:rotateXYZ\"]\n"
                 "        def Points \"CA\"\n        {\n            int[] residues = [<first>, ..., <last>]\n"
                 "            point3f[] points = [(<x>, <y>, <z>), ...]\n        }\n    }\n    ...\n}"),
    "blender": (f"a Blender Python script written from the whole to its parts (angstroms), using only the two helpers "
                f"below, which are already defined. {ELEMENTS} {FRAME} {ROT} First call element() for every element in "
                "chain order, then residues() for every element:\n\n" + scene.BLENDER_HELPERS
                + "\nWrite only literal element() and residues() calls with every number written out: no variables, loops, "
                "imports or other code.\n"
                + '\n# your script:\nelement("S1", "<helix|strand|loop>", <first>, <last>, location=(<x>, <y>, <z>), rotation=(<rx>, <ry>, <rz>))\n...\n'
                'residues("S1", [(<number>, (<x>, <y>, <z>)), ...])\n...'),
}


def prompt(seq: str, fmt: str) -> str:
    return (f"Below is the amino acid sequence of a protein of {len(seq)} residues. Predict its 3D structure and write it "
            f"in {SPEC[fmt]}\n\nWrite every residue, 1 to {len(seq)}. Give your best guess even if you are uncertain; "
            f"do not explain or refuse. Reply with the structure only.\n\nSequence:\n{seq}")
