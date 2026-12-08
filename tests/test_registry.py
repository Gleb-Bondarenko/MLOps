"""Integration tests of the model registry on a temporary MLflow store."""

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from hte_lab import registry
from hte_lab.pipeline import export_onnx, prepare, train_mlp
from hte_lab.pipeline.config import MLP_ONNX_PATH, TEST_PATH, read_table
from hte_lab.reagents import ROLES, ReagentCatalog
from hte_lab.registry import RegistryError
from hte_lab.serving import OnnxYieldModel
from hte_lab.tracking import log_run

pytestmark = pytest.mark.integration

LogRun = Callable[..., str]


@pytest.fixture
def log_mlp_run(project_dir: Path, monkeypatch: pytest.MonkeyPatch) -> LogRun:
    """A trained, exported MLP and a function that records runs of it."""
    database = (project_dir / "registry.db").as_posix()
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{database}")
    prepare.main()
    train_mlp.main()
    export_onnx.main()

    def log(rmse: float, hidden: str = "16", with_model: bool = True) -> str:
        return log_run(
            model_name="mlp",
            params={
                "mlp.hidden_sizes": hidden,
                "mlp.dropout": "0.0",
                "mlp.epochs": "5",
                "mlp.learning_rate": "0.01",
                "mlp.seed": "0",
                "data.test_reactions": "75",
            },
            metrics={"rmse": rmse, "mae": rmse / 2, "r2": 0.9, "top_recall": 0.8},
            tags={
                "git.commit": "abc123def4567890",
                "git.branch": "feature/x",
                "git.dirty": "false",
                "data.plates.md5": "plates-md5",
                "data.test.md5": "test-md5",
            },
            onnx_model=MLP_ONNX_PATH if with_model else None,
        )

    return log


def test_register_takes_the_newest_run_and_describes_it(log_mlp_run: LogRun) -> None:
    log_mlp_run(6.0)
    newest = log_mlp_run(5.0, hidden="32")

    version = registry.register()

    assert str(version.version) == "1"
    assert version.tags[registry.SOURCE_RUN_TAG] == newest
    assert version.tags[registry.ARCHIVED_TAG] == "false"
    assert "hidden_sizes=[32]" in version.description
    assert "Test RMSE 5.0000" in version.description
    assert "git abc123def456 (feature/x)" in version.description
    assert str(registry.resolve("challenger").version) == "1"


def test_promote_and_roll_back(log_mlp_run: LogRun) -> None:
    registry.register(log_mlp_run(6.0), alias="champion")
    registry.register(log_mlp_run(5.0))  # version 2, the challenger

    assert registry.promote("2") == ("1", "2")
    first = registry.resolve("1")
    assert first.aliases == []
    assert first.tags[registry.ARCHIVED_TAG] == "true"
    assert sorted(registry.resolve("2").aliases) == ["challenger", "champion"]

    assert registry.promote("1") == ("2", "1")  # roll back
    assert registry.resolve("1").tags[registry.ARCHIVED_TAG] == "false"
    assert str(registry.resolve("champion").version) == "1"
    second = registry.resolve("2")
    assert second.aliases == ["challenger"]
    assert second.tags[registry.ARCHIVED_TAG] == "false"


def test_unknown_alias_or_version(log_mlp_run: LogRun) -> None:
    registry.register(log_mlp_run(5.0))
    with pytest.raises(
        RegistryError, match=r"no alias 'production' \(aliases: @challenger\)"
    ):
        registry.resolve("production")
    with pytest.raises(RegistryError, match="no version '7'"):
        registry.resolve("7")


def test_nothing_registered_yet(log_mlp_run: LogRun) -> None:
    with pytest.raises(RegistryError, match="registered yet"):
        registry.resolve("champion")


def test_runs_without_a_model_cannot_be_registered(log_mlp_run: LogRun) -> None:
    bare = log_mlp_run(5.0, with_model=False)
    with pytest.raises(RegistryError, match="has no logged ONNX model"):
        registry.register(bare)
    with pytest.raises(RegistryError, match="No MLP run with a logged ONNX model"):
        registry.register()


def test_alias_and_version_load_the_same_model(log_mlp_run: LogRun) -> None:
    registry.register(log_mlp_run(5.0), alias="champion")
    catalog = ReagentCatalog.default()
    reactions = read_table(TEST_PATH)[list(ROLES)]

    by_alias = registry.load("champion", catalog).predict(reactions)
    by_version = registry.load("1", catalog).predict(reactions)
    local = OnnxYieldModel(MLP_ONNX_PATH, catalog).predict(reactions)

    assert np.array_equal(by_alias, by_version)
    assert np.array_equal(by_alias, local)


def test_command_line(log_mlp_run: LogRun, capsys: pytest.CaptureFixture) -> None:
    log_mlp_run(5.0)

    registry.main(["register"])
    assert "registered version 1" in capsys.readouterr().out
    registry.main(["promote", "--version", "1"])
    assert "champion: - -> 1" in capsys.readouterr().out
    registry.main(["list"])
    assert "| 1 | 16 | 0.0 | 5.0000 | 0.9000 | challenger, champion | false |" in (
        capsys.readouterr().out
    )
    registry.main(["predict", "--rows", "3"])
    out = capsys.readouterr().out
    assert "version 1" in out
    assert out.count("measured") == 3

    with pytest.raises(SystemExit) as stop:
        registry.main(["predict", "--model", "production"])
    assert stop.value.code == 2
    assert "error: " in capsys.readouterr().err
