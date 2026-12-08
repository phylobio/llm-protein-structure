from pathlib import Path

import numpy as np
import pytest

from structure_probe import scene
from structure_probe.structure import read

FILES = Path(__file__).parents[1] / "data/cache/files"


@pytest.fixture(scope="module")
def ubq():
    return read(str(FILES / "1UBQ.cif"), "1UBQ")


@pytest.mark.parametrize("fmt", scene.FORMATS)
def test_round_trip(ubq, fmt):
    text = scene.encode(ubq.xyz, ubq.names, fmt)
    got = scene.decode(text, fmt)
    assert sorted(got) == list(range(1, len(ubq) + 1))
    err = max(np.linalg.norm(got[i + 1] - ubq.xyz[i, 1]) for i in range(len(ubq)))
    assert err < (0.01 if fmt == "pdb" else 0.25)  # one decimal, and Euler angles to 0.1 deg


def test_elements_cover_the_chain(ubq):
    els = scene.elements(ubq.xyz)
    assert els[0][0] == 0 and els[-1][1] == len(ubq) - 1
    assert all(b[0] == a[1] + 1 for a, b in zip(els, els[1:]))
    assert {"H", "E"} <= {t for _, _, t in els}


def test_euler_round_trip():
    rng = np.random.default_rng(0)
    for _ in range(50):
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        w, x, y, z = q
        R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                      [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                      [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
        assert np.abs(scene.rot_xyz(scene.euler_xyz(R)) - R).max() < 1e-6


def test_blender_decoder_never_runs_code():
    evil = 'element("S1", "helix", 1, 2, location=(0, 0, 0), rotation=(0, 0, 0))\n__import__("os").system("touch /tmp/pwned")\nresidues("S1", [(1, (1.0, 0, 0))])'
    got = scene.decode(evil, "blender")
    assert not Path("/tmp/pwned").exists()
    assert np.allclose(got[1], [1, 0, 0])
