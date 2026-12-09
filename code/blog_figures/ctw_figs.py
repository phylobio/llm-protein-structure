"""blog/figs/ctw_foundation.html and ctw_layers.html: two concept figures from Compressing the World, for the
Discussion. Free.

Sources: blog/build/ctw/foundation.html and layers.html, copied from that post's _includes/compressing-the-world/
(XinmingTu.github.io; foundation as of fb66a93, 2026-12-09), and its ubiquitin cartoon at 192 px, 64 colours, inlined so the figure works on any host.
The figures keep their drawing; colours and fonts take this post's variables, the captions are shorter, and
intrinsic understanding is described as what it is: principles learned by compression, used like intuition (TEXT).

    uv run python blog/build/ctw_figs.py
"""

import base64
import re
from pathlib import Path

SRC = Path("blog/build/ctw")
VARS = {"ink": "ink", "body": "body", "muted": "muted", "line": "line", "panel": "panel", "bg": "bg", "accent": "accent",
        "accent-text": "accent-text", "point": "muted"}
CSS = """
#ID .ctw-lay, #ID .ctw-sp { display:block; width:100%; height:auto; overflow:visible; font-family:var(--sans); }
#ID .ctw-lay { max-width: 600px; margin: 0 auto; }  /* a concept sketch: smaller than the data figures */
#ID .lay-edge { stroke: var(--line); stroke-width: 1; }
#ID .lay-mid { fill: var(--panel); fill-opacity: 0.92; }
#ID .lay-top { fill: var(--bg); fill-opacity: 0.94; }
#ID .lay-thread { stroke: var(--ink); stroke-width: 1.2; stroke-dasharray: 1 4; stroke-linecap: round; }
#ID .lay-inkfill { fill: var(--ink); }
#ID .lay-accfill { fill: var(--accent); }
#ID .lay-arrow { fill: none; stroke: var(--accent); stroke-width: 1.2; stroke-dasharray: 3 3; }
#ID .lay-rule { stroke: var(--line); stroke-width: 1; }
#ID .lay-mono { font-family: var(--mono); font-size: 11px; }
#ID .lay-ink { fill: var(--ink); } #ID .lay-acc { fill: var(--accent-text); } #ID .lay-on { fill: #ffffff; }
#ID .lay-name { font-family: var(--serif); font-style: italic; font-size: 20px; fill: var(--ink); }
#ID .lay-desc { font-size: 11.5px; fill: var(--muted); }
#ID .lay-step { font-family: var(--serif); font-style: italic; font-size: 13px; fill: var(--muted); }
#ID .ctw-sp-v { display: none; }
@media (max-width: 600px) {
  #ID .ctw-sp-h { display: none; } #ID .ctw-sp-v { display: block; max-width: 420px; margin: 0 auto; }
  #ID .ctw-sp-v .sp-name { font-size: 15px; } #ID .ctw-sp-v .sp-shared { font-size: 15px; } #ID .ctw-sp-v .sp-gmname { font-size: 14px; }
  #ID .ctw-sp-v .sp-desc { font-size: 16px; } #ID .ctw-sp-v .sp-seq { font-size: 12.5px; }
}
#ID .sp-name { font-size: 10.5px; fill: var(--muted); letter-spacing: 0.01em; }
#ID .sp-own { stroke: var(--muted); stroke-width: 1; }
#ID .sp-hair { stroke: var(--line); stroke-width: 1; }
#ID .sp-shared { font-size: 10.5px; font-style: italic; fill: var(--accent-text); }
#ID .sp-desc { font-family: var(--serif); font-style: italic; font-size: 11px; fill: var(--ink); }
#ID .sp-seq { font-family: var(--mono); font-size: 9.5px; letter-spacing: 0.5px; fill: var(--ink); }
#ID .sp-gm { stroke: var(--accent); stroke-width: 1.4; }
#ID .sp-gmname { font-size: 10.5px; fill: var(--accent-text); letter-spacing: 0.01em; }
"""
CAPTIONS = {
    "foundation": "Specialist models each compress one kind of data and stop at its edge. What neighboring kinds share "
                  "sits between them, and only a model that spans them all learns it. From Compressing the World.",
    "layers": "Three ways a model can answer; one answer can use all three. Exact tools stay outside the model; a learned "
              "tool, such as a structure predictor, is a compression of data that a general model can take in. From "
              "Compressing the World.",
}
TEXT = {"layers": [('<text x="384" y="284" class="lay-desc">in the weights, in one pass;</text>',
                     '<text x="384" y="284" class="lay-desc">principles learned by compressing data,</text>'),
                    ('<text x="384" y="300" class="lay-desc">it decides when to think or call a tool</text>',
                     '<text x="384" y="300" class="lay-desc">used at once, like intuition</text>')]}
png = "data:image/png;base64," + base64.b64encode((SRC / "ubiquitin-cartoon.png").read_bytes()).decode()
for name, cap in CAPTIONS.items():
    fid = f"ctw_{name}"
    s = (SRC / f"{name}.html").read_text()
    for a, b in TEXT.get(name, []):
        assert s.count(a) == 1, a
        s = s.replace(a, b)
    s = re.sub(r"<figure[^>]*>", f'<figure class="fig" id="{fid}">\n<style>{CSS.replace("#ID", "#" + fid)}</style>', s, count=1)
    s = re.sub(r"<figcaption>.*?</figcaption>", f"<figcaption>{cap}</figcaption>", s, flags=re.S)
    s = re.sub(r"\{\{ '/assets/img/compressing-the-world/ubiquitin-cartoon\.png' \| relative_url \}\}", png, s)
    s = re.sub(r"var\(--ctw-([a-z-]+)\)", lambda m: f"var(--{VARS[m.group(1)]})", s)
    s = s.replace('id="ctw-lay-', f'id="{fid}-').replace("url(#ctw-lay-", f"url(#{fid}-")
    assert "{{" not in s and "--ctw-" not in s and "ctw-figure" not in s, name
    Path(f"blog/figs/{fid}.html").write_text(s)
    print("wrote", fid, len(s) // 1024, "KB")
