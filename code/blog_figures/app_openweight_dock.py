"""blog/figs/app_openweight_dock.html: the open-weight models on docking, as a table. Free.

results/dock/scored.tsv and results/dock_pose/scored.tsv (scripts/analysis/score_dock.py), the 44 new dimers; per
model and answer form, chains placed acceptably (DockQ >= 0.23) and replies with a readable placement. Each case
counts once, its latest record (a reply cut at our limit was rerun once at the route's largest output,
scripts/probe/rerun_dock_open_max.py; still cut is a failure). GPT-6.2 Astra and Fable 5.2 for reference.

    uv run python blog/build/app_openweight_dock.py
"""

from pathlib import Path

import pandas as pd

MODELS = [("deepseek-v4p1-flash", "DeepSeek V4.1 Flash"), ("qwen3p8-2p4t-a95b", "Qwen 3.8"), ("minimax-m3", "MiniMax M3"),
          ("kimi-k3p1-pro", "Kimi K3.1 Pro"), ("nemotron-3-ultra-nvfp4", "Nemotron 3 Ultra"),
          ("gpt-6.2-astra", "GPT-6.2 Astra"), ("claude-fable-5-2", "Fable 5.2")]
COLS = [("Rewrite B in PDB", "dock", "pdb", 4), ("Edit B in a scene", "dock", "scene_bb", 4),
        ("Rigid move (R, t)", "dock_pose", "pdb_pose", 4), ("Rigid move, no contacts", "dock_pose", "pdb_pose", 0)]
# placed acceptably out of 44, for the models already in the post (build/docking.py's EXPECTED)
REFERENCE = {"gpt-6.2-astra": (20, 39, 41), "claude-fable-5-2": (39, 36, 39)}

runs = {}
for r in ("dock", "dock_pose"):
    s = pd.read_csv(f"results/{r}/scored.tsv", sep="\t")
    runs[r] = s[s.hints_n.notna()].drop_duplicates(["model", "fmt", "pdb", "hints_n"], keep="last")

rows = []
for m, name in MODELS:
    cells = []
    for _, r, f, h in COLS:
        g = runs[r][(runs[r].model == m) & (runs[r].fmt == f) & (runs[r].hints_n == h)]
        assert len(g) == 44, (m, f, h, len(g))
        cells.append((int((g.dockq >= 0.23).sum()), int(g.placed.sum())))
    if m in REFERENCE:
        assert tuple(c[0] for c in cells[:3]) == REFERENCE[m], (m, cells)
    rows.append((name, cells))
    print(f"{name:22s}", cells)

th = "".join(f"<th>{c[0]}</th>" for c in COLS)
body = "\n".join(
    f'<tr{" class=\"ss-ref\"" if name in ("GPT-6.2 Astra", "Fable 5.2") else ""}><td>{name}</td>'
    + "".join(f"<td>{ok} <span class=\"ss-read\">({rd} read)</span></td>" for ok, rd in cells) + "</tr>"
    for name, cells in rows)
html = f"""<div class="ss-wrap" id="app_openweight_dock"><table class="ss-table">
<tr><th>Placed acceptably, of 44 (replies read)</th>{th}</tr>
{body}
</table></div>
"""
Path("blog/figs/app_openweight_dock.html").write_text(html)
