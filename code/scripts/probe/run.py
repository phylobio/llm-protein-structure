"""Run experiment A or B for some models -> results/<exp>/<model>.jsonl. Paid with --run.

    uv run python scripts/probe/run.py a claude-opus-5-5 --pilot          # counts and prompt tokens only
    uv run python scripts/probe/run.py a claude-opus-5-5 --pilot --run
    uv run python scripts/probe/run.py a claude-opus-5-5 --more --run    # A on data/recent_more.tsv too
    STRUCTURE_PROBE_NAMED=1 uv run python scripts/probe/run.py a ...       # the prompt names the next residue -> results/a_named
"""

import sys
from pathlib import Path

from structure_probe import probe

exp, models = sys.argv[1], sys.argv[2].split(",")
pilot = "--pilot" in sys.argv
if exp == "a":
    per_tier = {"famous": 4, "old": 8, "recent": 8} if pilot else {"famous": 9, "old": 40, "recent": 22}
    orig = "--orig" in sys.argv  # deposited coordinates, PDB only (paired with the rotated PDB cases)
    raw = "--raw" in sys.argv  # plain continuation of the bare context (raw:<model> on Fireworks)
    cases = probe.cases_a(per_tier, 1 if pilot else 3, *(("orig", ("pdb",)) if orig else ()), raw=raw)
    if "--more" in sys.argv:  # the further new proteins (data/recent_more.tsv), same cuts and rotation; no table_o
        cases = probe.cases_a({}, 3, fmts=("pdb", "cif", "table", "angles"), rows=list(probe.more_new().itertuples()))
    fmts = next((a.split("=")[1].split(",") for a in sys.argv if a.startswith("--fmts=")), None)
    if fmts:  # only these formats, e.g. --fmts=pdb,cif,table,angles
        cases = [c for c in cases if c["fmt"] in fmts]
    max_tokens = 400 if raw else 8000
else:
    per_tier = {"famous": 6, "old": 4, "recent": 4} if pilot else {"famous": 9, "old": 20, "recent": 22}
    cases, max_tokens = probe.cases_b(per_tier), 32000
    if "--check" in sys.argv:  # a few obscure cases, to see the prompt is followed
        cases = [c for c in cases if c["tier"] == "old" and c["cond"] in ("file_pdb:moved", "file_cif:orig")][:4]
GUESS = "Give your best guess even if you are uncertain. Do not explain or refuse. "  # as in llm-bioseq-probe
if "--guess" in sys.argv:  # for models that decline the plain prompt
    cases = [{**c, "prompt": c["prompt"].replace("Predict how it continues. ", "Predict how it continues. " + GUESS, 1)} for c in cases]
print(f"{len(cases)} cases, {probe.prompt_tokens(cases):,} prompt tokens (o200k)")
if "--run" not in sys.argv:
    print(cases[0]["prompt"][:1500])
    raise SystemExit("dry run; pass --run")
for m in models:
    tag = "_check" if "--check" in sys.argv else "_pilot" if pilot else ""
    tag += "_guess" if "--guess" in sys.argv else ""
    tag += "_orig" if "--orig" in sys.argv else ""
    tag += "_raw" if "--raw" in sys.argv else ""
    probe.run(cases, m, Path(f"results/{exp}{tag}{probe.SUFFIX}/{m}.jsonl"), max_tokens)
