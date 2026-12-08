from pathlib import Path

import numpy as np
import pytest

from structure_probe import layer2

FILES = Path(__file__).parents[1] / "data/cache/files"


@pytest.fixture(scope="module")
def adk():
    if not (FILES / "1AKE.cif").exists() or not (FILES / "4AKE.cif").exists():
        pytest.skip("adenylate kinase files not downloaded")
    return layer2.pair(str(FILES / "4AKE.cif"), "4AKE_1", str(FILES / "1AKE.cif"), "1AKE_1", 7)


def test_frames_differ_but_distances_match_the_files(adk):
    a, b = adk
    assert np.abs(a.xyz[:, 1].mean(0) - b.xyz[:, 1].mean(0)).max() > 1  # each conformation has its own pose
    raw = layer2.residues(str(FILES / "4AKE.cif"), "4AKE_1")
    first = min(raw)
    i, j = 10, 150
    true = np.linalg.norm(raw[a.num[i] + first - 1][1][1] - raw[a.num[j] + first - 1][1][1])
    assert abs(layer2.dist(a, i, j) - true) < 1e-6


def test_flips_flip_and_stable_stay(adk):
    a, b = adk
    qs = layer2.questions(a, b, 7)
    ans_a, ans_b = layer2.answers(a, qs, "pdb"), layer2.answers(b, qs, "pdb")
    for q, x, y in zip(qs, ans_a, ans_b):
        if q["kind"] == "flip":
            assert x != y
        if q["kind"] == "stable":
            assert x == y


def test_parse_takes_the_last_json_object():
    reply = 'thinking {"q1": 1}\n```json\n{"q1": "A", "q2": 12.5, "q3": 7}\n```'
    assert layer2.parse(reply, 4) == ["A", 12.5, 7, None]
