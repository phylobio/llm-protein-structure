from pathlib import Path

import numpy as np

from structure_probe import formats, rollout
from structure_probe.providers import Reply
from structure_probe.structure import Chain, posed, read

FILES = Path(__file__).parents[1] / "data/cache/files"


def test_perfect_model_scores_one(monkeypatch):
    chain = posed(read(str(FILES / "1UBQ.cif"), "1UBQ"), 3)

    def oracle(model, prompt, max_tokens):  # writes the true residues it is asked for
        k = int(prompt.split("finish residue ")[1].split()[0])
        end = int(prompt.split(" to ")[1].split(",")[0])
        ctx = formats.write(chain, k, "pdb")
        if end < len(chain):  # through residue end: drop the N, CA, C that start residue end + 1
            return Reply(formats.write(chain, end + 1, "pdb")[len(ctx):].rsplit("\n", 3)[0], "end_turn", usage={})
        return Reply(formats.write(chain, end, "pdb")[len(ctx):], "end_turn", usage={})

    monkeypatch.setattr(rollout, "call", oracle)
    r = rollout.rollout(chain, "oracle", with_seq=False)
    pred = np.array(r["pred"])
    assert r["written"] == len(chain) - rollout.K_C
    assert np.abs(pred - chain.xyz[rollout.K_C:, :3]).max() < 0.01
    whole = np.concatenate([chain.xyz[: rollout.K_C, 1], pred[:, 1]])
    assert rollout.lddt_ca(whole, chain.xyz[:, 1], rollout.K_C) > 0.99
    assert rollout.tm_score(pred[:, 1], chain.xyz[rollout.K_C:, 1]) > 0.99


def test_scores_fall_for_a_wrong_prediction():
    chain = read(str(FILES / "1UBQ.cif"), "1UBQ")
    true = chain.xyz[:, 1]
    noisy = true + np.random.default_rng(0).normal(scale=3.0, size=true.shape)
    noisy[:20] = true[:20]
    assert rollout.lddt_ca(noisy, true, 20) < 0.6
    assert rollout.tm_score(noisy[20:], true[20:]) < 0.6
    missing = noisy.copy()
    missing[40:] = np.nan
    assert rollout.lddt_ca(missing, true, 20) < rollout.lddt_ca(noisy, true, 20)


def test_parse_residues_reads_shifted_columns_by_their_fields():
    # as Muse Spark wrote them in experiment C: a y of -34.178 pushes every later column one place right
    reply = ("ATOM     80  O   GLN A  20      17.305  -34.178  -30.711  1.00  0.00           O\n"
             "ATOM     81  N   LEU A  21      19.098  -35.510  -30.667  1.00  0.00           N\n"
             "ATOM     82  CA  LEU A  21      18.875  -35.765  -29.252  1.00  0.00           C\n"
             "ATOM     83  C   LEU A  21      19.532  -37.042  -28.801  1.00  0.00           C\n"
             "ATOM     84  N   GLY A  22      20.100  -37.900  -29.600  1.00  0.00           N\n"
             "ATOM     85  CA  GLY A  22      20.700  -39.150  -29.200  1.00  0.00           C\n"
             "ATOM     86  C   GLY A  22      22.200  -39.100  -29.300  1.00  0.00           C")
    res = rollout.parse_residues(reply, 20)
    assert [name for name, _ in res] == ["LEU", "GLY"]
    assert np.allclose(res[0][1]["CA"], [18.875, -35.765, -29.252]) and np.allclose(res[1][1]["C"], [22.2, -39.1, -29.3])
