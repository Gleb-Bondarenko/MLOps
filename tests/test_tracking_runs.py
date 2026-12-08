"""Integration tests: evaluations recorded in a real, temporary MLflow store."""

from pathlib import Path

import mlflow
import mlflow.onnx
import pytest
from mlflow.entities import Run
from mlflow.tracking import MlflowClient

from hte_lab.pipeline import evaluate, export_onnx, prepare, train, train_mlp
from hte_lab.tracking import EXPERIMENT_NAME, MODEL_URI_TAG, run_author

pytestmark = pytest.mark.integration


@pytest.fixture
def tracked_project(project_dir: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The temporary project with tracking on, writing to its own database.

    The database path is absolute and unique per test: MLflow caches database
    connections by URI, so a shared relative URI could reach another test's
    database.
    """
    database = (project_dir / "mlflow.db").as_posix()
    monkeypatch.setenv("HTE_LAB_TRACKING", "on")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{database}")
    monkeypatch.setenv("HTE_LAB_RUN_NAME", "test")
    return project_dir


def only_run() -> Run:
    runs = mlflow.search_runs(experiment_names=[EXPERIMENT_NAME], output_format="list")
    assert len(runs) == 1
    return runs[0]


def test_baseline_evaluation_is_recorded(tracked_project: Path) -> None:
    prepare.main()
    train.main()
    evaluate.main(["baseline"])

    run = only_run()
    assert run.info.run_name == "baseline-test"
    assert run.data.tags["model"] == "baseline"
    assert run.data.params["train.alpha"] == "1.0"
    assert run.data.params["prepare.test_size"] == "0.25"
    assert run.data.params["data.test_reactions"] == "75"
    assert set(run.data.metrics) == {"rmse", "mae", "r2", "top_recall"}
    assert len(run.data.tags["data.train.md5"]) == 32
    assert run.data.tags["mlflow.user"] == run_author()


def test_mlp_evaluation_is_recorded_with_curve_and_files(
    tracked_project: Path,
) -> None:
    prepare.main()
    train_mlp.main()
    evaluate.main(["mlp"])

    run = only_run()
    client = MlflowClient()
    assert run.data.params["mlp.hidden_sizes"] == "16"
    curve = client.get_metric_history(run.info.run_id, "train_loss")
    assert [point.step for point in curve] == [1, 2, 3, 4, 5]
    files = {item.path for item in client.list_artifacts(run.info.run_id)}
    assert {"mlp.pt", "mlp.json", "mlp_training.csv", "parity_mlp.png"} <= files


def test_no_run_when_tracking_is_off(
    tracked_project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HTE_LAB_TRACKING", "off")
    prepare.main()
    train.main()
    evaluate.main(["baseline"])

    assert not (tracked_project / "mlflow.db").exists()


def test_run_inside_a_dvc_experiment(
    tracked_project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("HTE_LAB_RUN_NAME")
    monkeypatch.setenv("DVC_EXP_NAME", "moony-lees")
    monkeypatch.setenv("MLFLOW_EXPERIMENT_NAME", "dropout-seeds")
    prepare.main()
    train.main()
    evaluate.main(["baseline"])

    runs = mlflow.search_runs(experiment_names=["dropout-seeds"], output_format="list")
    assert len(runs) == 1
    assert runs[0].info.run_name == "baseline-moony-lees"
    assert runs[0].data.tags["dvc.experiment"] == "moony-lees"


def test_mlp_run_logs_the_onnx_model(tracked_project: Path) -> None:
    prepare.main()
    train_mlp.main()
    export_onnx.main()
    evaluate.main(["mlp"])

    uri = only_run().data.tags[MODEL_URI_TAG]
    assert uri.startswith("models:/")
    graph = mlflow.onnx.load_model(uri)
    assert [tensor.name for tensor in graph.graph.input] == ["features"]
