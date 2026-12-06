from pathlib import Path

import pytest

from hte_lab.pipeline.config import load_params, read_table

pytestmark = pytest.mark.unit


def test_load_params_reads_one_section(tmp_path: Path) -> None:
    path = tmp_path / "params.yaml"
    path.write_text("train:\n  alpha: 2.5\nother:\n  x: 1\n", encoding="utf-8")
    assert load_params("train", path) == {"alpha": 2.5}


def test_load_params_missing_section(tmp_path: Path) -> None:
    path = tmp_path / "params.yaml"
    path.write_text("train:\n  alpha: 2.5\n", encoding="utf-8")
    with pytest.raises(KeyError):
        load_params("mlp", path)


def test_read_table_parses_floats_exactly(tmp_path: Path) -> None:
    text = "yield\n10.65781182\n0.1\n33.33333333\n"
    path = tmp_path / "table.csv"
    path.write_text(text, encoding="utf-8")

    table = read_table(path)

    assert [repr(value) for value in table["yield"]] == [
        "10.65781182",
        "0.1",
        "33.33333333",
    ]
    assert table.to_csv(index=False, lineterminator="\n") == text
