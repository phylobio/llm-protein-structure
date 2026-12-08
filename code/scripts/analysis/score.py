"""Score experiment A or B replies -> results/<dir>/scored.tsv, and print a summary. Free.

A, per reply, for the first residue after the cut, in the frame the model saw:
- parsed: the reply gives N, CA and C of that residue;
- ca_err: distance of its C-alpha from the true one (A);
- psi_err, phi_err: angular error of psi(k) and phi(k+1) built from the true context and the
  prediction (degrees);
- cn: the predicted C(k)-N(k+1) bond length (1.33 when chemically sound);
- the same errors for a baseline that copies the previous residue's angles (base_*), and the psi
  and phi errors of the nearest-neighbour baseline (knn_*, structure_probe.baseline), and of the same baseline given
  the next residue's amino acid (knn_named_*), as the named prompts (results/*_named) give the models.
B, per reply: residues written, and the run of residues from the cut whose C-alpha is within
2 A of the truth; for whole files in their deposited frame, also the characters matching the
file exactly (text_run).

    uv run python scripts/analysis/score.py results/a_pilot
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from structure_probe import baseline, formats, probe
from structure_probe.structure import dihedral, extend, internal, posed

TOL_B = 2.0


def angdiff(a: float, b: float) -> float:
    return abs((a - b + 180) % 360 - 180)


def residue_errors(xyz: np.ndarray, k: int, pred: np.ndarray) -> dict:
    """xyz: true (L, 4, 3); pred: (3, 3) N, CA, C of residue index k."""
    n0, ca0, c0 = xyz[k - 1, :3]
    t_psi, t_phi = dihedral(n0, ca0, c0, xyz[k, 0]), dihedral(c0, *xyz[k, :3])
    return {"ca_err": float(np.linalg.norm(pred[1] - xyz[k, 1])),
            "psi_err": angdiff(dihedral(n0, ca0, c0, pred[0]), t_psi),
            "phi_err": angdiff(dihedral(c0, *pred), t_phi),
            "cn": float(np.linalg.norm(pred[0] - c0))}


def score_a(recs: list[dict]) -> pd.DataFrame:
    df = probe.all_structures().set_index("pdb")
    chains, rows = {}, []
    for r in recs:
        if "error" in r:
            continue
        if r["pdb"] not in chains:
            s = df.loc[r["pdb"]]
            s = s.copy()
            s["pdb"] = r["pdb"]
            ch = probe.chain_of(s)
            chains[r["pdb"]] = ch if r.get("frame") == "orig" else posed(ch, probe.pose_seed(r["pdb"]))
        ch, k = chains[r["pdb"]], r["k"]
        ang = internal(ch.xyz)
        base = extend(ch.xyz[:k, :3], [(*ang[k - 2, 2:], ang[k - 1, 0], ang[k - 1, 1])])[0]
        row = {k_: r[k_] for k_ in ("model", "pdb", "tier", "k", "fmt", "stop")}
        row["frame"] = r.get("frame", "moved")
        row.update({f"base_{n}": v for n, v in residue_errors(ch.xyz, k, base).items()})
        knn_psi, knn_phi = baseline.predict(ang[:, [0, 2]], k - 1)
        row["knn_psi_err"] = angdiff(knn_psi, ang[k - 1, 2])
        row["knn_phi_err"] = angdiff(knn_phi, ang[k, 0])
        named_psi, named_phi = baseline.predict(ang[:, [0, 2]], k - 1, ch.names[k])  # also given the next amino acid
        row["knn_named_psi_err"] = angdiff(named_psi, ang[k - 1, 2])
        row["knn_named_phi_err"] = angdiff(named_phi, ang[k, 0])
        try:
            pred = formats.parse(r["text"], r["fmt"], ch.xyz, k)
        except Exception:
            pred = np.zeros((0, 3, 3))
        row["parsed"] = len(pred) > 0
        if len(pred):
            row.update(residue_errors(ch.xyz, k, pred[0]))
        row["out_tokens"] = r["usage"].get("output_tokens")
        rows.append(row)
    return pd.DataFrame(rows)


def score_b(recs: list[dict], cut: bool) -> pd.DataFrame:
    df = probe.structures().set_index("pdb")
    rows = []
    for r in recs:
        if "error" in r:
            continue
        s = df.loc[r["pdb"]].copy()
        s["pdb"] = r["pdb"]
        fmt, frame = r["cond"].split(":")
        _, seen, opts = probe.context_b(s, r["cond"], cut)
        k = probe.K_B
        try:
            pred = formats.parse(r["text"], fmt, seen.xyz, k, **opts)
        except Exception:
            pred = np.zeros((0, 3, 3))
        truth = seen.xyz[k:k + probe.N_B, :3]
        n = min(len(pred), len(truth))
        err = np.linalg.norm(pred[:n, 1] - truth[:n, 1], axis=1) if n else np.zeros(0)
        run = int(np.argmax(err > TOL_B)) if (err > TOL_B).any() else n
        row = {"model": r["model"], "pdb": r["pdb"], "tier": r["tier"], "cond": r["cond"], "stop": r["stop"],
               "written": len(pred), "run_2A": run, "ca_err_first5": float(err[:5].mean()) if n >= 5 else np.nan,
               "out_tokens": r["usage"].get("output_tokens")}
        if frame == "orig" and fmt.startswith("file_"):
            ch = probe.chain_of(s)
            end = min(k + probe.N_B, len(ch))
            text = (probe.FILES / f"{r['pdb']}.{fmt[5:]}").read_text()
            if fmt == "file_pdb":
                full, ctx = formats.file_pdb(text, ch, end, cut=False), formats.file_pdb(text, ch, k, cut=cut)
            else:
                full, ctx = formats.file_cif(text, ch, end, cut=False)[0], formats.file_cif(text, ch, k, cut=cut)[0]
            row["text_run"] = formats.text_run(r["text"], full[len(ctx):])
            row["text_total"] = len(formats.records(full[len(ctx):]))
        rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    d = Path(sys.argv[1])
    recs = [json.loads(ln) for p in sorted(d.glob("*.jsonl")) for ln in p.open()]
    errors = sum("error" in r for r in recs)
    if d.name.startswith("a"):
        out = score_a(recs)
        g = out.groupby(["model", "tier", "fmt"])
        summary = g.agg(n=("parsed", "size"), parsed=("parsed", "mean"), ca_err=("ca_err", "median"),
                        base_ca=("base_ca_err", "median"), psi_err=("psi_err", "median"), base_psi=("base_psi_err", "median"),
                        phi_err=("phi_err", "median"), base_phi=("base_phi_err", "median"), cn=("cn", "median"),
                        tokens=("out_tokens", "mean"))
    else:
        out = score_b(recs, cut=d.name != "b_pilot")  # the first pilot ended files with whole residues
        summary = out.groupby(["model", "cond", "tier"]).agg(n=("written", "size"), written=("written", "mean"),
                                                               run_2A=("run_2A", "mean"), err5=("ca_err_first5", "median"),
                                                               tokens=("out_tokens", "mean"))
        if "text_run" in out:
            summary = summary.join(out.groupby(["model", "cond", "tier"]).text_run.mean())
    out.to_csv(d / "scored.tsv", sep="\t", index=False)
    pd.set_option("display.width", 200)
    print(f"{len(recs)} replies, {errors} errors")
    print(summary.round(2).to_string())
