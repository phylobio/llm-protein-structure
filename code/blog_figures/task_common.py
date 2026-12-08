"""Shared by blog/build/task_next.py, task_chain.py and task_dock.py: the three "what we asked" schematics.

Each figure is one row of three steps, given -> the model writes -> scored, with PDB lines trimmed to atom,
residue, number and x y z (one decimal), taken from the real prompt and reply. The fragment is written from
blog/build/task_template.html with the figure's data.
"""

import json
from pathlib import Path

TEMPLATE = Path("blog/build/task_template.html")
TITLES = {"task_next": "The task: write the next residue", "task_chain": "The task: continue the whole chain",
          "task_dock": "The task: put chain B back"}


def trim(line: str, chain: bool = False) -> str:
    """A PDB ATOM line as `atom residue [chain] number  x y z`, coordinates to one decimal."""
    atom, res, ch, num = line[12:16].strip(), line[17:20], line[21], int(line[22:26])
    xyz = "".join(f"{float(line[c:c + 8]):7.1f}" for c in (30, 38, 46))
    return f"{atom:<3s} {res}{' ' + ch if chain else ''} {num:3d} {xyz}"


def write(name: str, model_var: str, data: dict, caption: str, template: str | None = None) -> None:
    html = (Path(template) if template else TEMPLATE).read_text().replace("--MODEL", f"--{model_var}").replace("TX", name)
    html = html.replace("CAPTION", caption).replace("/*DATA*/{}/*END*/", "/*DATA*/" + json.dumps(data, separators=(",", ":")) + "/*END*/")
    head, rest = html.split("\n", 1)  # the <figure> line, then a title above everything else
    html = f'{head}\n<div class="fig-title">{TITLES[name]}</div>\n{rest}'
    Path(f"blog/figs/{name}.html").write_text(html)


def plane(points, along=None, dims=2):
    """A 2D projection of 3D points (angstroms, y up) onto their principal plane; with `along`, x follows that
    direction (projected into the plane), so a chain can read left to right. dims=3 keeps the depth as z
    (a right-handed frame), which is how a 3D view first shows them."""
    import numpy as np

    points = np.asarray(points)
    c = points.mean(0)
    v = np.linalg.svd(points - c)[2]
    x = v[0] if along is None else along - np.dot(along, v[2]) * v[2]
    x = x / np.linalg.norm(x)
    y = np.cross(v[2], x)
    axes = np.stack([x, y, np.cross(x, y)][:dims])
    return lambda p: np.round((np.asarray(p) - c) @ axes.T, 2).tolist()
