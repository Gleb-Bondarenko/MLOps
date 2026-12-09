"""Record model evaluations as MLflow runs.

Every evaluation becomes one run: the model's parameters, its training curve,
test metrics, tags that tie the run to the exact code and data, and the files
needed to inspect it. Runs go to a local SQLite database unless
MLFLOW_TRACKING_URI points elsewhere, so no server has to be running.

Environment variables:
    HTE_LAB_TRACKING: "off" (or 0/false/no) disables tracking; on by default.
    HTE_LAB_RUN_NAME: a label added to the run name, e.g. "wide-net". Inside
        ``dvc exp run`` the DVC experiment's name is used when no label is set.
    MLFLOW_TRACKING_URI: where runs are stored; sqlite:///mlflow.db by default.
    MLFLOW_EXPERIMENT_NAME: the MLflow experiment that collects the runs,
        "hte-lab-yields" by default; a separate study, such as repeating runs
        with several seeds, can go to an experiment of its own.
"""

import getpass
import hashlib
import json
import os
import subprocess
import time
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import yaml

DEFAULT_TRACKING_URI = "sqlite:///mlflow.db"
EXPERIMENT_NAME = "hte-lab-yields"
MODEL_URI_TAG = "model.uri"


def tracking_enabled() -> bool:
    """Whether evaluations should be recorded in MLflow."""
    value = os.environ.get("HTE_LAB_TRACKING", "on").strip().lower()
    return value not in {"0", "off", "false", "no"}


def tracking_uri() -> str:
    """Where runs are stored."""
    return os.environ.get("MLFLOW_TRACKING_URI", "").strip() or DEFAULT_TRACKING_URI


def experiment_name() -> str:
    """The MLflow experiment that collects the runs."""
    return os.environ.get("MLFLOW_EXPERIMENT_NAME", "").strip() or EXPERIMENT_NAME


def dvc_experiment() -> str:
    """Name of the DVC experiment being run, or "" outside ``dvc exp run``.

    DVC passes it to every stage command in the DVC_EXP_NAME variable.
    """
    return os.environ.get("DVC_EXP_NAME", "").strip()


def run_name(model_name: str) -> str:
    """``model_name`` plus a label: HTE_LAB_RUN_NAME, else the DVC experiment."""
    label = os.environ.get("HTE_LAB_RUN_NAME", "").strip() or dvc_experiment()
    return f"{model_name}-{label}" if label else model_name


def experiment_tags() -> dict[str, str]:
    """A tag linking the run to its DVC experiment, if there is one."""
    name = dvc_experiment()
    return {"dvc.experiment": name} if name else {}


def flatten_params(params: Mapping[str, Any], prefix: str) -> dict[str, str]:
    """Turn ``{"hidden_sizes": [128, 64]}`` into ``{"mlp.hidden_sizes": "128,64"}``.

    Lists become comma-separated strings so they show as one readable cell in
    the MLflow comparison table.
    """
    flat: dict[str, str] = {}
    for key, value in params.items():
        if isinstance(value, list | tuple):
            value = ",".join(str(item) for item in value)
        flat[f"{prefix}.{key}"] = str(value)
    return flat


def file_md5(path: Path) -> str:
    """MD5 of a file's bytes, the same hash DVC records for it."""
    return hashlib.md5(path.read_bytes()).hexdigest()


def _git(*args: str) -> str:
    """Run a git command and return its output without surrounding whitespace."""
    result = subprocess.run(["git", *args], capture_output=True, text=True, check=True)
    return result.stdout.strip()


def run_author() -> str:
    """Who ran the evaluation: git's user.name, else the operating-system user.

    git's name is the one that signs the commits, so it stays correct on any
    computer where git is set up, unlike the OS account name.
    """
    try:
        name = _git("config", "user.name")
    except (OSError, subprocess.CalledProcessError):
        name = ""
    return name or getpass.getuser()


def git_tags() -> dict[str, str]:
    """Commit, branch and whether the working tree has uncommitted changes.

    A container has neither git nor the repository; there the commit comes
    from HTE_LAB_GIT_COMMIT, which the image records when it is built.
    """
    try:
        return {
            "git.commit": _git("rev-parse", "HEAD"),
            "git.branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
            "git.dirty": str(bool(_git("status", "--porcelain"))).lower(),
        }
    except (OSError, subprocess.CalledProcessError):
        return {
            "git.commit": os.environ.get("HTE_LAB_GIT_COMMIT", "").strip() or "unknown",
            "git.branch": "unknown",
            "git.dirty": "unknown",
        }


def data_tags(plates_pointer: Path, files: Mapping[str, Path]) -> dict[str, str]:
    """Hashes that identify the data: the DVC-tracked plates and given files."""
    tags: dict[str, str] = {}
    if plates_pointer.is_file():
        pointer = yaml.safe_load(plates_pointer.read_text(encoding="utf-8"))
        tags["data.plates.md5"] = pointer["outs"][0]["md5"]
    for name, path in files.items():
        tags[f"data.{name}.md5"] = file_md5(path)
    return tags


def log_run(
    *,
    model_name: str,
    params: Mapping[str, str],
    metrics: Mapping[str, float],
    tags: Mapping[str, str],
    history: Iterable[float] = (),
    artifacts: Iterable[Path] = (),
    onnx_model: Path | None = None,
) -> str:
    """Record one evaluation as an MLflow run and return the run ID.

    ``onnx_model``, if given, is logged as an MLflow model, the form the
    model registry accepts; its URI is kept in the run's ``model.uri`` tag.
    """

    import mlflow
    from mlflow.entities import Metric
    from mlflow.tracking import MlflowClient

    mlflow.set_tracking_uri(tracking_uri())
    mlflow.set_experiment(experiment_name())

    # mlflow.user is the run's author; tags given here override MLflow's
    # default, the operating-system account name.
    author = {"mlflow.user": run_author()}
    with mlflow.start_run(run_name=run_name(model_name), tags=author) as run:
        mlflow.set_tags({"model": model_name, **tags})
        mlflow.log_params(dict(params))
        mlflow.log_metrics(dict(metrics))

        now = int(time.time() * 1000)
        curve = [
            Metric("train_loss", float(loss), now, step)
            for step, loss in enumerate(history, start=1)
        ]
        if curve:
            # One batched call instead of one database write per epoch.
            MlflowClient().log_batch(run.info.run_id, metrics=curve)

        for path in artifacts:
            mlflow.log_artifact(str(path))
        if onnx_model is not None:
            mlflow.set_tag(MODEL_URI_TAG, log_onnx_model(onnx_model))
        return run.info.run_id


def log_onnx_model(path: Path) -> str:
    """Log an exported ONNX graph as an MLflow model; returns its model URI.

    The signature records the input and output tensors, so the registry shows
    what the model expects: a float32 batch of one-hot reagent features.
    """
    import mlflow.onnx
    import numpy as np
    import onnx
    from mlflow.models import ModelSignature
    from mlflow.types.schema import Schema, TensorSpec

    from hte_lab.serving import FEATURES_KEY, INPUT_NAME, OUTPUT_NAME

    proto = onnx.load(str(path))
    metadata = {entry.key: entry.value for entry in proto.metadata_props}
    n_features = len(json.loads(metadata[FEATURES_KEY]))
    float32 = np.dtype(np.float32)
    signature = ModelSignature(
        inputs=Schema([TensorSpec(float32, (-1, n_features), INPUT_NAME)]),
        outputs=Schema([TensorSpec(float32, (-1, 1), OUTPUT_NAME)]),
    )
    info = mlflow.onnx.log_model(
        proto, name="model", signature=signature, pip_requirements=["onnxruntime"]
    )
    return info.model_uri
