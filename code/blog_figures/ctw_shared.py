"""blog/figs/ctw_shared.html: one rotation moves a kitchen and a protein together, from Compressing the World, for the
Discussion. Free.

Sources: blog/build/ctw/one-grammar.html (the figure) and spectrum.html (the procedural kitchen and the ubiquitin
PDB lines it shares through window.CTW_KITCHEN and CTW_UBQ), copied from that post's _includes/compressing-the-world/
(XinmingTu.github.io, 9881577). Here the figure is self-contained: the kitchen generator and the ubiquitin lines are
inlined, colours take this post's variables, 3Dmol is the copy the post's other 3D views load (window.__mol), and it
turns only while on screen.

    uv run python blog/build/ctw_shared.py
"""

import json
import re
from pathlib import Path

SRC = Path("blog/build/ctw")
spec = (SRC / "spectrum.html").read_text()
fig = (SRC / "one-grammar.html").read_text()

# the kitchen: from "let seed = 7;" to the last part (the cup), as in spectrum.html
kitchen = spec[spec.index("    let seed = 7;"): spec.index("    // One colour per object")]
assert "rect(\"cup\"" in kitchen
ubq = json.loads(re.search(r"const U = (\{.*?\});\n", spec).group(1))["pdb"]
assert ubq.startswith("ATOM")

# the figure's drawing code, between its init's first line and its closing
body = fig[fig.index("    const root = document.querySelector(\".ctw-same\");"): fig.index("  document.readyState")]
body = body.replace('const root = document.querySelector(".ctw-same");\n    if (!root || !window.CTW_KITCHEN || !window.$3Dmol) return;\n    const pts = window.CTW_KITCHEN;',
                    'const root = fig.querySelector(".ctw-same");\n    if (!root || !window.$3Dmol) return;')
assert "const pts" not in body and "fig.querySelector" in body
for a, b in {"--ctw-point": "--muted", "--ctw-ink": "--ink", "--ctw-accent-text": "--accent-text", "--ctw-accent": "--accent",
             "--ctw-bg": "--bg", "--ctw-muted": "--muted"}.items():
    body = body.replace(f'"{a}"', f'"{b}"')
body = body.replace("italic 11px 'Source Serif 4', Georgia, serif", "italic 11px Georgia, serif")
body = body.replace("viewer.addModel(window.CTW_UBQ, \"pdb\");", "viewer.addModel(UBQ, \"pdb\");")
# turn only while on screen
body = body.replace("const tick = () => { if (idle && !reduce) turn(0.004); requestAnimationFrame(tick); };",
                    "let seen = false; new IntersectionObserver(es => { seen = es[0].isIntersecting; }).observe(root);\n"
                    "    const tick = () => { if (idle && !reduce && seen) turn(0.004); requestAnimationFrame(tick); };")
assert "&& seen)" in body
body = body.replace("if (!ctwGL) { ctwNoGL(el); new ResizeObserver(drawKitchen).observe(canvas); drawKitchen(); return; }",
                    "if (!ctwGL) { el.textContent = \"\"; new ResizeObserver(drawKitchen).observe(canvas); drawKitchen(); return; }")
assert "ctwNoGL" not in body

html = """<figure class="fig" id="ctw_shared">
<style>
#ctw_shared .ctw-same { display: grid; grid-template-columns: 1fr auto 1fr; gap: 14px; }
#ctw_shared .ctw-same-panel { position: relative; height: 240px; cursor: grab; touch-action: none; }
#ctw_shared .ctw-same-panel:active { cursor: grabbing; }
#ctw_shared .ctw-same-panel canvas, #ctw_shared .ctw-same-mol { position: absolute; inset: 0 0 22px 0; width: 100%; height: calc(100% - 22px); }
#ctw_shared .ctw-same-mol { pointer-events: none; }
#ctw_shared .ctw-same-panel span { position: absolute; left: 0; right: 0; bottom: 0; text-align: center; font-family: var(--sans); font-size: 13px; color: var(--muted); }
#ctw_shared .ctw-same-mid { align-self: center; text-align: center; width: 92px; padding-bottom: 22px; }
#ctw_shared .ctw-same-axes { display: block; width: 76px; height: 76px; margin: 0 auto; }
#ctw_shared .ctw-same-mid div { font-family: var(--serif); font-style: italic; font-size: 14px; line-height: 1.25; color: var(--accent-text); margin-top: 2px; }
@media (max-width: 600px) { #ctw_shared .ctw-same-panel { height: 200px; } #ctw_shared .ctw-same { gap: 6px; } #ctw_shared .ctw-same-mid { width: 64px; } }
</style>
<div class="ctw-same">
  <div class="ctw-same-panel"><canvas aria-label="A point cloud of a kitchen"></canvas><span>a kitchen</span></div>
  <div class="ctw-same-mid"><canvas class="ctw-same-axes" aria-label="The shared x, y, z axes, rotating with both"></canvas><div>shared<br>geometry</div></div>
  <div class="ctw-same-panel"><div class="ctw-same-mol" aria-label="The ubiquitin structure"></div><span>a protein</span></div>
</div>
<figcaption>One rotation moves both: turning a room and turning a protein are the same rigid motion, an element of SE(3).
Drag either to turn the two together. From Compressing the World.</figcaption>
<script>
(() => {
  const fig = document.getElementById("ctw_shared");
  const UBQ = UBQ_JSON;
  const ctwGL = (() => { try { const c = document.createElement("canvas"); return !!(window.WebGLRenderingContext && (c.getContext("webgl") || c.getContext("experimental-webgl"))); } catch (e) { return false; } })();
  // A small procedural kitchen, in metres (from Compressing the World): x across, y up, z depth.
KITCHEN
  const init = () => {
BODY  const URL = "https://cdn.jsdelivr.net/npm/3dmol@2.4.2/build/3Dmol-min.js";
  window.__mol = window.__mol || new Promise(r => { const s = document.createElement("script"); s.src = URL; s.onload = r; document.head.appendChild(s); });
  window.__mol.then(init);
})();
</script>
</figure>
"""
html = html.replace("UBQ_JSON", json.dumps(ubq)).replace("KITCHEN", kitchen.rstrip()).replace("BODY", body)
Path("blog/figs/ctw_shared.html").write_text(html)
print(len(html), "bytes")
