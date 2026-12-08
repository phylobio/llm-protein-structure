"""Data for blog/figs/psi.html: next-residue psi error by model and input format, with the
nearest-neighbour baseline, for all proteins and for new proteins only. Free.

Definitions follow scripts/figures/chart_data.py: an unparsed reply counts as 180 degrees, the
estimate is the median over all cuts, the interval a 95% bootstrap over proteins.

    uv run python blog/build/psi.py
"""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from structure_probe import formats, probe
from structure_probe.structure import posed

RNG = np.random.default_rng(0)
FIG = Path("blog/figs/psi.html")
MODELS = [("Anthropic", "claude-fable-5-2", "Fable 5.2", "fable"), ("Anthropic", "claude-opus-5-5", "Opus 5.5", "opus55"),
          ("Anthropic", "claude-opus-5", "Opus 5", "opus5"), ("Anthropic", "claude-opus-4-8", "Opus 4.8", "opus48"),
          ("Anthropic", "claude-opus-4-7", "Opus 4.7", "opus47"), ("OpenAI", "gpt-6.2-astra", "GPT-6.2 Astra", "astra"), ("OpenAI", "gpt-6.2-sol", "GPT-6.2 Sol", "gpt"),
          ("Google", "gemini-4-carbon-or", "Gemini 4 Carbon", "carbon"), ("Google", "gemini-4-neon-or", "Gemini 4 Neon", "neon"),
          ("Meta", "muse-spark-1.3", "Muse Spark 1.3", "muse"), ("Open-weight", "kimi-k3p1-pro", "Kimi K3.1 Pro", "kimi")]
FMTS = [("pdb", "PDB"), ("cif", "mmCIF"), ("table", "Coordinate table")]
SCOPES = {"all": None, "new": "recent"}


def ci(g: pd.DataFrame, col: str, n: int = 2000) -> list:
    groups = [v[col].to_numpy(float) for _, v in g.groupby("pdb")]
    est = np.median(np.concatenate(groups))
    boot = [np.median(np.concatenate([groups[i] for i in RNG.integers(0, len(groups), len(groups))])) for _ in range(n)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return [round(float(est), 1), round(float(lo), 1), round(float(hi), 1)]


def reasoning_tokens(model: str) -> dict:
    """[median, share of replies with any] reasoning (thinking) tokens per format, from the usage the provider returned."""
    out = {}
    for line in open(f"results/a/{model}.jsonl"):
        r = json.loads(line)
        if "error" in r:
            continue
        u = r["usage"]
        d = u.get("completion_tokens_details") or u.get("output_tokens_details") or {}
        t = d.get("reasoning_tokens", d.get("thinking_tokens"))
        out.setdefault(r["fmt"], []).append(0 if t is None else t)
    return {f: [int(np.median(v)), round(float(np.mean(np.array(v) > 0)), 3)] for f, v in out.items()}


def snippets() -> dict:
    """Residue 21's CA as the prompts write it (crambin, 1CRN, rotated as in the run), shortened to fit a panel
    header: [text, highlighted] segments, "..." where columns are left out (the trailing columns are dropped)."""
    s = probe.structures().set_index("pdb").loc["1CRN"].copy()
    s["pdb"] = "1CRN"
    ch = posed(probe.chain_of(s), probe.pose_seed("1CRN"))
    out = {}
    for f, _ in FMTS:
        lines = formats.write(ch, 22, f).splitlines()
        if f == "pdb":
            t = lines[81].split()  # ATOM 82 CA THR A 21 x y z ...
            out[f] = [[" ".join(t[:3]) + " \u2026 ", 0], [" ".join(t[6:9]), 1]]
        elif f == "cif":
            t = lines[1 + len(formats.CIF_COLUMNS) + 81].split()  # ATOM 82 C CA . THR A 1 21 ? x y z ...
            out[f] = [[" ".join(t[:4]) + " \u2026 ", 0], [" ".join(t[10:13]), 1]]
        else:
            t = lines[-2].split()  # res aa N_xyz CA_xyz C_xyz
            out[f] = [[" ".join(t[:2]) + " \u2026 ", 0], [" ".join(t[5:8]), 1]]
    return out


def notes() -> dict:
    """What the "see the layout" schematics draw, read off the same residue as the snippets (crambin residue 21's
    CA, rotated as in the run): PDB's fixed character columns (checked against the real line), mmCIF's number of
    named columns and where x y z sit among them, the coordinate table's columns; one real token per format."""
    s = probe.structures().set_index("pdb").loc["1CRN"].copy()
    s["pdb"] = "1CRN"
    ch = posed(probe.chain_of(s), probe.pose_seed("1CRN"))
    ln = formats.write(ch, 22, "pdb").splitlines()[81]
    # PDB columns (0-based, end exclusive) up to z; the rest of the line (occupancy, B, element) is drawn as one box
    cols = [["record", 0, 6], ["atom no.", 6, 11], ["atom", 12, 16], ["residue", 17, 20], ["chain", 21, 22],
            ["residue no.", 22, 26], ["x", 30, 38], ["y", 38, 46], ["z", 46, 54], ["…", 54, len(ln)]]
    want = ["ATOM", "82", "CA", "THR", "A", "21"] + ln.split()[6:9]
    assert [ln[a:b].strip() for _, a, b in cols[:9]] == want, ln
    assert all(ln[b:c].strip() == "" for (_, _, b), (_, c, _) in zip(cols, cols[1:])), ln  # only blanks between
    cif = formats.write(ch, 22, "cif").splitlines()
    nc = len(formats.CIF_COLUMNS)
    assert cif[1:1 + nc] == [f"_atom_site.{c}" for c in formats.CIF_COLUMNS]
    xi = formats.CIF_COLUMNS.index("Cartn_x")
    assert cif[1 + nc + 81].split()[xi] == ln[30:38].strip()
    tab = formats.write(ch, 22, "table").splitlines()
    assert tab[0].split()[:5] == ["res", "aa", "N_x", "N_y", "N_z"] and len(tab[0].split()) == 11
    return {"pdb": {"cols": cols, "width": len(ln), "example": ln[30:38].strip()},
            "cif": {"n": nc, "x_at": xi, "prefix": "_atom_site.", "example": formats.CIF_COLUMNS[xi]},
            "table": {"example": tab[-2].split()[5]}}


a = pd.read_csv("results/a/scored.tsv", sep="\t")
a["psi"] = a.psi_err.fillna(180.0)
assert (a.groupby(["pdb", "k"]).knn_psi_err.nunique() == 1).all()  # the baseline does not depend on model or format
base_rows = a.drop_duplicates(["pdb", "k"])

data = {"models": [], "baseline": {}, "n": {}, "cuts": {}, "snip": snippets(), "notes": notes(), "fmts": FMTS}
for sc, tier in SCOPES.items():
    b = base_rows if tier is None else base_rows[base_rows.tier == tier]
    data["baseline"][sc] = ci(b, "knn_psi_err")
    data["n"][sc] = int(b.pdb.nunique())
    data["cuts"][sc] = len(b)
# a model is shown once each format has every cut scored (a run still in progress is left out)
skipped = [m for _, m, _, _ in MODELS if any(((a.model == m) & (a.fmt == f)).sum() < len(base_rows) for f, _ in FMTS)]
if skipped:
    print("not yet fully scored, left out:", skipped)
for lab, m, name, var in MODELS:
    if m in skipped:
        continue
    tok = reasoning_tokens(m)
    row = {"lab": lab, "name": name, "var": var, "tok": {f: tok[f] for f, _ in FMTS}, "est": {}, "unparsed": {}}
    for f, _ in FMTS:
        sel = a[(a.model == m) & (a.fmt == f)]
        assert len(sel), (m, f)
        row["unparsed"][f] = int(sel.psi_err.isna().sum())
        for sc, tier in SCOPES.items():
            row["est"][f"{f}:{sc}"] = ci(sel if tier is None else sel[sel.tier == tier], "psi")
    data["models"].append(row)

html = FIG.read_text()
html = re.sub(r"const DATA = .*?;\n", lambda _: "const DATA = " + json.dumps(data, separators=(",", ":")) + ";\n", html, count=1)
FIG.write_text(html)
for r in data["models"]:
    print(f"{r['name']:16s}", "  ".join(f"{f}:{r['est'][f + ':all']} new {r['est'][f + ':new'][0]}" for f, _ in FMTS), r["tok"])
print("baseline", data["baseline"], data["n"])
print(json.dumps(data["snip"], indent=1))
