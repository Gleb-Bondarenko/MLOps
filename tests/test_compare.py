"""Tests of the seed-repeat comparison: statistics on tables, then MLflow."""

import math
from pathlib import Path

import pandas as pd
import pytest

from hte_lab import compare
from hte_lab.tracking import log_run


def runs_table() -> pd.DataFrame:
    """Two dropout levels, three seeds; dropout 0.1 is better for two seeds."""
    return pd.DataFrame(
        {
            "mlp.dropout": ["0.0", "0.0", "0.0", "0.1", "0.1", "0.1"],
            "mlp.seed": ["1", "2", "3", "1", "2", "3"],
            "rmse": [5.0, 5.2, 5.4, 4.8, 5.1, 5.5],
            "r2": [0.96, 0.95, 0.94, 0.97, 0.96, 0.93],
        }
    )


@pytest.mark.unit
class TestStatistics:
    def test_levels_are_in_numeric_order(self) -> None:
        values = pd.Series(["0.1", "0.05", "1e-3", "0.1", None])
        assert compare.levels(values) == ["1e-3", "0.05", "0.1"]

    def test_levels_of_text_are_alphabetical(self) -> None:
        assert compare.levels(pd.Series(["relu", "gelu"])) == ["gelu", "relu"]

    def test_summary(self) -> None:
        summary = compare.summarize(runs_table(), "mlp.dropout", ("rmse", "r2"))
        assert list(summary.index) == ["0.0", "0.1"]
        assert summary.loc["0.0", ("runs", "")] == 3
        assert summary.loc["0.0", ("rmse", "mean")] == pytest.approx(5.2)
        assert summary.loc["0.0", ("rmse", "std")] == pytest.approx(0.2)

    def test_paired_difference(self) -> None:
        d = compare.paired_difference(
            runs_table(), "mlp.dropout", "mlp.seed", "rmse", "0.0", "0.1"
        )
        # differences per seed: -0.2, -0.1, +0.1
        assert d.pairs == 3
        assert d.mean == pytest.approx(-0.2 / 3)
        assert d.better == 2
        assert 0 < d.p_value < 1

    def test_higher_is_better_for_r2(self) -> None:
        d = compare.paired_difference(
            runs_table(), "mlp.dropout", "mlp.seed", "r2", "0.0", "0.1"
        )
        assert d.better == 2  # r2 rose for seeds 1 and 2

    def test_unpaired_runs_are_left_out(self) -> None:
        runs = runs_table().drop(index=5)  # seed 3 has no dropout-0.1 run
        d = compare.paired_difference(
            runs, "mlp.dropout", "mlp.seed", "rmse", "0.0", "0.1"
        )
        assert d.pairs == 2

    def test_no_p_value_from_a_single_pair(self) -> None:
        runs = runs_table().iloc[[0, 3]]
        d = compare.paired_difference(
            runs, "mlp.dropout", "mlp.seed", "rmse", "0.0", "0.1"
        )
        assert d.pairs == 1
        assert math.isnan(d.p_value)

    def test_markdown_tables(self) -> None:
        runs = runs_table()
        summary = compare.format_summary(
            compare.summarize(runs, "mlp.dropout", ("rmse",)), "mlp.dropout"
        )
        assert "| mlp.dropout | runs | rmse |" in summary
        assert "| 0.0 | 3 | 5.2000 ± 0.2000 |" in summary

        d = compare.paired_difference(
            runs, "mlp.dropout", "mlp.seed", "rmse", "0.0", "0.1"
        )
        paired = compare.format_paired([d], "mlp.dropout", "mlp.seed")
        assert "(mlp.dropout=0.1) - (mlp.dropout=0.0)" in paired
        assert "| rmse | 3 | -0.0667 |" in paired
        assert "2 of 3 |" in paired


@pytest.fixture
def study(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    """A temporary MLflow store with a dropout-by-seed study of four runs."""
    database = (tmp_path / "mlflow.db").as_posix()
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{database}")
    monkeypatch.setenv("MLFLOW_EXPERIMENT_NAME", "dropout-seeds")
    for dropout, seed, rmse in [
        (0.0, 1, 5.3),
        (0.0, 2, 5.4),
        (0.1, 1, 5.1),
        (0.1, 2, 5.0),
    ]:
        log_run(
            model_name="mlp",
            params={"mlp.dropout": str(dropout), "mlp.seed": str(seed)},
            metrics={"rmse": rmse, "mae": rmse / 2, "r2": 0.96, "top_recall": 0.9},
            tags={},
        )
    return "dropout-seeds"


@pytest.mark.integration
def test_load_runs(study: str) -> None:
    runs = compare.load_runs(study)
    assert len(runs) == 4
    assert {"mlp.dropout", "mlp.seed", "rmse", "top_recall"} <= set(runs.columns)


@pytest.mark.integration
def test_unknown_experiment_gives_no_runs(study: str) -> None:
    assert compare.load_runs("no-such-experiment").empty


@pytest.mark.integration
def test_main_prints_both_tables(study: str, capsys: pytest.CaptureFixture) -> None:
    compare.main(["--factor", "mlp.dropout"])
    out = capsys.readouterr().out
    assert "4 mlp runs in MLflow experiment 'dropout-seeds'" in out
    assert "| 0.0 | 2 | 5.3500 ± 0.0707 |" in out
    assert "| rmse | 2 | -0.3000 |" in out


@pytest.mark.integration
def test_main_without_runs(study: str) -> None:
    with pytest.raises(SystemExit, match="No mlp runs with parameter mlp.width"):
        compare.main(["--factor", "mlp.width"])
