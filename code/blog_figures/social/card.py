"""blog/social/card.png: the post's link preview (1200x630 at 2x). Free.

card.html draws ubiquitin (residues 1-72, and 73 as the next residue) from the backbone atoms it holds. Where
blog/build/ctw/spectrum.html is present, this first refills them from its ubiquitin PDB lines, with the base view: the
sheet toward us, the helix across.

    PLAYWRIGHT_NODEJS_PATH=$(which node) uv run --with playwright --with numpy python -I blog/social/card.py
"""

import asyncio
import json
import re
from pathlib import Path

import numpy as np
from playwright.async_api import async_playwright

HERE = Path(__file__).resolve().parent
CHROME = Path.home() / ".cache/ms-playwright/chromium-1234/chrome-linux64/chrome"
# the left view (VX, VY, VZ) and the rigid motion's rotation (TZ, TY), radians
VIEW = dict(VX=0.5, VY=-0.3, VZ=0.0, TZ=-1.6, TY=0.0)

# the backbone comes from blog/build/ctw/spectrum.html; without it (the data repository) card.html already holds it
html = (HERE / "card.html").read_text()
src = HERE.parent / "build/ctw/spectrum.html"
if src.exists():
    pdb = json.loads(re.search(r"const U = (\{.*?\});\n", src.read_text()).group(1))["pdb"]
    atoms = {(int(l[22:26]), l[12:16].strip()): [float(l[30:38]), float(l[38:46]), float(l[46:54])]
             for l in pdb.splitlines() if l.startswith("ATOM")}
    bb = [[atoms[(r, a)] for a in ("N", "CA", "C", "O")] for r in range(1, 74)]
    ca = np.array([b[1] for b in bb[:72]])
    strand = ca[[r - 1 for a, b in ((1, 7), (10, 17), (40, 45), (48, 49), (66, 72)) for r in range(a, b + 1)]]
    nrm = np.linalg.svd(strand - strand.mean(0))[2][2]
    hel = ca[33] - ca[22]
    u = hel - hel.dot(nrm) * nrm
    u /= np.linalg.norm(u)
    V0 = np.array([u, np.cross(nrm, u), nrm])
    html = re.sub(r"const V0 = /\*V0\*/[^;]*;", lambda m: "const V0 = /*V0*/" + json.dumps(np.round(V0, 4).tolist()) + ";", html, count=1)
    html = re.sub(r"const BB = /\*BB\*/[^;]*;", lambda m: "const BB = /*BB*/" + json.dumps(bb) + ";", html, count=1)
    (HERE / "card.html").write_text(html)
page = html
for k, v in VIEW.items():
    page = re.sub(rf"\b{k}\b(?=[)])", str(v), page)
(HERE / ".card_page.html").write_text(page)


async def main() -> None:
    async with async_playwright() as pw:
        b = await pw.chromium.launch(executable_path=str(CHROME))
        pg = await b.new_page(viewport={"width": 1200, "height": 630}, device_scale_factor=2)
        await pg.goto((HERE / ".card_page.html").as_uri())
        await pg.evaluate("document.fonts.ready")
        await pg.screenshot(path=str(HERE / "card.png"))
        await b.close()
    (HERE / ".card_page.html").unlink()


asyncio.run(main())
