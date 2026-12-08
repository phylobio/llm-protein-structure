"""Data for blog/figs/spectrum.html: ubiquitin (PDB 1UBQ) as name, sequence, PDB file and density map. Free.

Ported from the approved spectrum figure of the post "Compressing the world" (read-only, from the
XinmingTu.github.io checkout): its sequence and PDB text. Keeps the first PDB lines for display and
the heavy-atom coordinates (2 decimals) from which the figure simulates the density map, and the
backbone lines for the cartoon.

    uv run python blog/build/spectrum.py
"""

import json
import re
import subprocess
from pathlib import Path

FRAG = Path("blog/figs/spectrum.html")
SRC = ["git", "-C", str(Path.home() / "Project/XinmingTu.github.io"), "show",
       "FETCH_HEAD:_includes/compressing-the-world/spectrum.html"]

src = subprocess.run(SRC, capture_output=True, text=True, check=True).stdout
U = json.loads(re.search(r"const U = (\{.*?\});\n", src).group(1))
lines = [ln for ln in U["pdb"].splitlines() if ln.startswith(("ATOM", "HETATM"))]
xyz = [round(float(ln[c:c + 8]), 2) for ln in lines for c in (30, 38, 46)]
backbone = "\n".join(ln[:54] for ln in lines if ln[12:16].strip() in ("N", "CA", "C", "O"))
data = {"pdb": "1UBQ", "name": "ubiquitin", "seq": U["seq"], "head": lines[:6], "n_atoms": len(lines), "xyz": xyz,
        "backbone": backbone}
blob = json.dumps(data, separators=(",", ":"))
html = FRAG.read_text()
html, n = re.subn(r"/\*DATA\*/.*?/\*END\*/", lambda _: f"/*DATA*/{blob}/*END*/", html, flags=re.S)
assert n == 1
FRAG.write_text(html)
print(data["pdb"], len(data["seq"]), "residues,", data["n_atoms"], "atoms")
