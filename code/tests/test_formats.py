from pathlib import Path

import numpy as np
import pytest

from structure_probe import formats
from structure_probe.structure import extend, internal, posed, read

FILES = Path(__file__).parents[1] / "data/cache/files"


@pytest.fixture(scope="module")
def chain():
    return read(str(FILES / "1UBQ.cif"), "1UBQ")


def reply_after(full: str, context: str) -> str:
    assert full.startswith(context)
    return full[len(context):]


@pytest.mark.parametrize("fmt", formats.FORMATS)
def test_round_trip(chain, fmt):
    c = posed(chain, 7)
    k = 30
    pred = formats.parse(reply_after(formats.write(c, k + 5, fmt), formats.write(c, k, fmt)), fmt, c.xyz, k)
    assert pred.shape == (5, 3, 3)
    tol = 0.3 if fmt == "angles" else 0.01  # one-decimal angles and standard bond lengths
    assert np.abs(pred - c.xyz[k:k + 5, :3]).max() < tol


def test_rebuild_whole_chain(chain):
    ang = internal(chain.xyz)
    rows = [(*ang[i - 1, 2:], ang[i, 0], ang[i, 1]) for i in range(1, len(chain))]
    built = extend(chain.xyz[:1, :3], rows)
    ca_err = np.linalg.norm(built[:, 1] - chain.xyz[1:, 1], axis=1)
    assert ca_err.max() < 0.5  # exact angles, standard bond lengths


@pytest.mark.parametrize("fmt", ["file_pdb", "file_cif"])
def test_whole_files(chain, fmt):
    text = (FILES / f"1UBQ.{fmt[5:]}").read_text()
    k = 30
    if fmt == "file_pdb":
        ctx, full, cols = formats.file_pdb(text, chain, k), formats.file_pdb(text, chain, k + 5), None
    else:
        (ctx, cols), (full, _) = formats.file_cif(text, chain, k), formats.file_cif(text, chain, k + 5)
    reply = reply_after(full, ctx)
    pred = formats.parse(reply, fmt, chain.xyz, k, after=chain.auth[k - 1], cif_columns=cols)
    assert np.abs(pred - chain.xyz[k:k + 5, :3]).max() < 0.01
    assert formats.text_run(reply, reply) == len(formats.records(reply)) > 1000


# Replies whose answer is there but not in the exact layout asked for (seen in experiment A).

def test_pdb_record_with_shifted_columns_is_read_by_its_fields():
    reply = ("ATOM     85  N   ASP A  22       7.779  12.233  27.835  1.00 15.98           N\n"
             "ATOM     86  CA   ASP A  22       8.651  12.013  26.682  1.00 17.45           C\n"  # one space too many
             "ATOM     87  C   ASP A  22     -10.113-112.246  27.056  1.00 17.89           C")  # y runs into x
    pred = formats.parse_pdb(reply, 21)
    assert np.allclose(pred[0], [[7.779, 12.233, 27.835], [8.651, 12.013, 26.682], [-10.113, -112.246, 27.056]])


def test_cif_row_with_one_extra_column_before_the_coordinates():
    rows = [f"ATOM {i} {a[0]} {a} . ARG A 1 64 1 ? {x} 2.000 3.000 1.00 21.30 ? 64 ARG A {a} 1"
            for i, (a, x) in enumerate((("N", "1.000"), ("CA", "1.500"), ("C", "2.000")))]
    pred = formats.parse_cif("\n".join(rows), 63, formats.CIF_COLUMNS)
    assert np.allclose(pred[0][:, 0], [1.0, 1.5, 2.0]) and np.allclose(pred[0][:, 1:], [2.0, 3.0])
    after = [r.replace(" 1 64 1 ? ", " 1 64 ? ").replace(" 3.000 ", " 3.000 9.9 ") for r in rows]  # extra after z
    assert len(formats.parse_cif("\n".join(after), 63, formats.CIF_COLUMNS)) == 0


def test_table_row_as_html_or_after_the_rest_of_the_previous_row():
    nine = " ".join(f"{v:.2f}" for v in range(9))
    html = "<tr>" + "".join(f"<td>{t}</td>" for t in ["12", "K"] + nine.split()) + "</tr>"
    for reply in (html, f"-27.93 14.84 29.46 12 K {nine}"):
        assert np.allclose(formats.parse_table(reply, 11)[0].ravel(), range(9))
    twelve = " ".join(f"{v:.2f}" for v in range(12))
    assert np.allclose(formats.parse_table(f"23.72 16.08 19.32 12 I {twelve}", 11, (14, 11))[0].ravel(), range(9))
    assert len(formats.parse_table(f"-27.93 14.84 29.46 13 K {nine}", 11)) == 0  # not the next residue


def test_angles_link_values_after_a_label(chain):
    ctx = chain.xyz[:, :3]
    reply = "12 psi omega CA-C-N C-N-CA: 8.5 179.0 116.5 122.0\n13 X -95.0 110.5 135.0 178.5 116.0 121.5"
    assert formats.parse_angles(reply, ctx, 12).shape == (1, 3, 3)
