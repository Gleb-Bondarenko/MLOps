"""Integration tests: each pipeline stage on files, in a temporary project."""

import json
from pathlib import Path

import pandas as pd
import pytest

from hte_lab.model import MLPYieldModel
from hte_lab.pipeline import evaluate, prepare, train, train_mlp
from hte_lab.pipeline.config import (
    BASELINE_METRICS_PATH,
    BASELINE_MODEL_PATH,
    MLP_HISTORY_PATH,
    MLP_METRICS_PATH,
    MLP_MODEL_PATH,
    SUMMARY_PATH,
    TEST_PATH,
    TRAIN_PATH,
    read_table,
)
from hte_lab.reagents import ReagentCatalog
from hte_lab.space import ReactionSpace

pytestmark = pytest.mark.integration

METRIC_NAMES = {"rmse", "mae", "r2", "top_recall"}


def test_prepare_writes_split_and_summary(project_dir: Path) -> None:
    prepare.main()

    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    assert summary == {
        "plates": [1, 2],
        "wells": 302,
        "reactions": 300,
        "train": 225,
        "test": 75,
    }
    train_table = read_table(TRAIN_PATH)
    assert list(train_table.columns) == prepare.COLUMNS
    assert train_table["reaction_index"].is_monotonic_increasing


def test_prepare_is_reproducible_byte_for_byte(project_dir: Path) -> None:
    prepare.main()
    first = (TRAIN_PATH.read_bytes(), TEST_PATH.read_bytes())
    prepare.main()
    assert (TRAIN_PATH.read_bytes(), TEST_PATH.read_bytes()) == first


def test_prepare_keeps_yields_exact(project_dir: Path) -> None:
    space = ReactionSpace(ReagentCatalog.default())
    exact = ["10.65781182", "0.1", "33.33333333", "71.25"]
    rows = [
        {
            "plate": 3,
            "aryl_halide": space[index].aryl_halide,
            "ligand": space[index].ligand,
            "base": space[index].base,
            "additive": space[index].additive,
            "yield": value,  # written as text, exactly as a lab file would hold it
        }
        for index, value in zip(range(7, len(space), 11), exact, strict=False)
    ]
    plate3 = project_dir / "data" / "plates" / "plate3.csv"
    pd.DataFrame(rows).to_csv(plate3, index=False, lineterminator="\n")

    prepare.main()

    written = TRAIN_PATH.read_text(encoding="utf-8") + TEST_PATH.read_text(
        encoding="utf-8"
    )
    for value in exact:
        assert f",{value}\n" in written


def test_baseline_stages(project_dir: Path) -> None:
    prepare.main()
    train.main()
    evaluate.main(["baseline"])

    assert BASELINE_MODEL_PATH.is_file()
    metrics = json.loads(BASELINE_METRICS_PATH.read_text(encoding="utf-8"))
    assert set(metrics) == METRIC_NAMES


def test_mlp_stages(project_dir: Path) -> None:
    prepare.main()
    train_mlp.main()
    evaluate.main(["mlp"])

    assert MLP_MODEL_PATH.is_file()
    history = pd.read_csv(MLP_HISTORY_PATH)
    assert list(history.columns) == ["epoch", "loss"]
    assert list(history["epoch"]) == [1, 2, 3, 4, 5]
    metrics = json.loads(MLP_METRICS_PATH.read_text(encoding="utf-8"))
    assert set(metrics) == METRIC_NAMES
    assert 0.0 <= metrics["top_recall"] <= 1.0


def test_saved_mlp_predicts_test_reactions(project_dir: Path) -> None:
    prepare.main()
    train_mlp.main()

    model = MLPYieldModel.load(MLP_MODEL_PATH, ReagentCatalog.default())
    predictions = model.predict(read_table(TEST_PATH))

    assert predictions.shape == (75,)
    assert ((predictions >= 0) & (predictions <= 100)).all()


def test_evaluate_rejects_unknown_model(project_dir: Path) -> None:
    with pytest.raises(SystemExit):
        evaluate.main(["forest"])


def test_train_needs_prepared_data(project_dir: Path) -> None:
    with pytest.raises(FileNotFoundError):
        train.main()
