"""Edit a structure: rotate the C-terminal part rigidly about a hinge axis, write the whole edited
structure in the same format, and answer two questions about its consequences.

The moved part starts at an element boundary near 60% of the chain, so it is made of whole
elements: in the hierarchical formats only those elements' poses need to change.
"""

import random

import numpy as np

from structure_probe import scene

ANGLE = 40.0


def rotation(axis: np.ndarray, deg: float) -> np.ndarray:
    a = axis / np.linalg.norm(axis)
    t = np.radians(deg)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K


def task(xyz: np.ndarray, seed: int) -> dict:
    """The moved part (first index), hinge, axis, the target C-alphas and two consequence questions
    whose answers flip with the edit (None if no flip is found)."""
    rng = random.Random(seed)
    L, ca = len(xyz), xyz[:, 1]
    starts = [s for s, _, _ in scene.elements(xyz) if 0.4 * L <= s <= 0.75 * L]
    first = min(starts, key=lambda s: abs(s - 0.6 * L)) if starts else int(0.6 * L)
    v = np.array([rng.gauss(0, 1) for _ in range(3)])
    axis = v / np.linalg.norm(v)
    R, pivot = rotation(axis, ANGLE), ca[first]
    target = ca.copy()
    target[first:] = (ca[first:] - pivot) @ R.T + pivot
    qs = []
    for _ in range(4000):
        p = rng.randrange(0, first - 5)
        q, r = rng.sample(range(first + 3, L), 2)
        before = np.linalg.norm(ca[q] - ca[p]) < np.linalg.norm(ca[r] - ca[p])
        after = np.linalg.norm(target[q] - target[p]) < np.linalg.norm(target[r] - target[p])
        gap = abs(np.linalg.norm(target[q] - target[p]) - np.linalg.norm(target[r] - target[p]))
        if before != after and gap >= 3 and all(p != x[0] for x in qs):
            qs.append((p, q, r, q if after else r))
        if len(qs) == 2:
            break
    return {"first": first, "axis": axis, "pivot": pivot, "target": target, "questions": qs}


def prompt(text: str, fmt: str, t: dict, L: int) -> str:
    a = t["axis"]
    how = {"pdb": "move every atom of those residues",
           "usd_flat": "move the C-alpha of every one of those residues",
           "scene": "change only the rows of the elements that move (their centre and their z and x axes); their residue rows stay as they are",
           "usd_tree": "change only the transforms of the elements that move (their translate and rotateXYZ); their points stay as they are",
           "blender": "change only the element() calls of the elements that move (their location and rotation); their residues() calls stay as they are"}[fmt]
    qs = " ".join(f"q{k}: after the edit, which C-alpha is closer to that of residue {p + 1}: residue {q + 1} or residue {r + 1}?"
                  for k, (p, q, r, _) in enumerate(t["questions"], 1))
    return (f"Below is a protein structure of {L} residues. Edit it: rotate residues {t['first'] + 1} to {L} as one rigid body by "
            f"{ANGLE:.0f} degrees about the axis through the C-alpha of residue {t['first'] + 1} with direction "
            f"({a[0]:.3f}, {a[1]:.3f}, {a[2]:.3f}), counterclockwise when looking from the tip of that direction back toward "
            f"the axis (right-hand rule). Every other residue stays where it is. In this format, {how}. Write the whole edited "
            f"structure in exactly the same format, then, on a last line, answer: ANSWERS: q1=<residue number>, q2=<residue number>. "
            f"{qs} Do not use any tools.\n\n{text}")
