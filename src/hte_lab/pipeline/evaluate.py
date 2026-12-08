"""Stage: measure a trained model on the test set and record the run.

Run as ``python -m hte_lab.pipeline.evaluate baseline`` or ``... mlp``.

Besides the usual regression errors, the stage reports a campaign-style
metric: if we ran only the test reactions the model ranks in its top 10%,
what share of the truly best 10% would we find? Every evaluation is also
recorded as an MLflow run (see hte_lab.tracking).
"""

import argparse
import json
import math
import tempfile
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from hte_lab import tracking
from hte_lab.metrics import top_fraction_recall
from hte_lab.pipeline.config import (
    BASELINE_METRICS_PATH,
    BASELINE_MODEL_PATH,
    MLP_HISTORY_PATH,
    MLP_METRICS_PATH,
    MLP_MODEL_PATH,
    MLP_ONNX_PATH,
    PARAMS_PATH,
    TEST_PATH,
    TRAIN_PATH,
    load_params,
    read_table,
)
from hte_lab.plots import save_parity_plot
from hte_lab.reagents import ROLES, ReagentCatalog

# model name -> (model file, metrics file)
MODELS: dict[str, tuple[Path, Path]] = {
    "baseline": (BASELINE_MODEL_PATH, BASELINE_METRICS_PATH),
    "mlp": (MLP_MODEL_PATH, MLP_METRICS_PATH),
}

PLATES_POINTER = Path("data/plates.dvc")


def evaluate(model: Any, test: pd.DataFrame, top_fraction: float) -> dict[str, float]:
    """Regression errors and top-fraction recall of a model on a test table.

    ``model`` is anything with ``predict(table) -> yields in percent``.
    """
    actual = test["yield"].to_numpy()
    predicted = np.asarray(model.predict(test[list(ROLES)]), dtype=float)

    n_picked = math.ceil(top_fraction * len(test))
    picked = np.argsort(-predicted, kind="stable")[:n_picked]
    recall = top_fraction_recall(actual.tolist(), picked.tolist(), top_fraction)

    return {
        "rmse": round(float(root_mean_squared_error(actual, predicted)), 4),
        "mae": round(float(mean_absolute_error(actual, predicted)), 4),
        "r2": round(float(r2_score(actual, predicted)), 4),
        "top_recall": round(recall, 4),
    }


def load_model(name: str, path: Path) -> Any:
    """Load a saved model of the given kind."""
    if name == "mlp":
        # Imported here so the baseline stage does not have to load PyTorch.
        from hte_lab.model import MLPYieldModel

        return MLPYieldModel.load(path, ReagentCatalog.default())
    return joblib.load(path)


def model_params(name: str, model: Any) -> dict[str, str]:
    """Parameters read from the trained model itself, not from params.yaml.

    This way the run records exactly what the saved model was trained with.
    """
    if name == "mlp":
        return tracking.flatten_params(model.config.to_params(), "mlp")
    return tracking.flatten_params({"alpha": model.named_steps["ridge"].alpha}, "train")


def track_evaluation(
    name: str,
    model: Any,
    test: pd.DataFrame,
    metrics: dict[str, float],
    model_path: Path,
    metrics_path: Path,
) -> str:
    """Record one evaluation as an MLflow run; returns the run ID."""
    params = model_params(name, model)
    params |= tracking.flatten_params(load_params("prepare"), "prepare")
    params |= tracking.flatten_params(load_params("evaluate"), "evaluate")
    params |= {"data.train_reactions": str(len(read_table(TRAIN_PATH)))}
    params |= {"data.test_reactions": str(len(test))}

    tags = tracking.git_tags()
    tags |= tracking.data_tags(PLATES_POINTER, {"train": TRAIN_PATH, "test": TEST_PATH})
    tags |= tracking.experiment_tags()

    history: list[float] = []
    artifacts = [model_path, metrics_path, PARAMS_PATH]
    onnx_model: Path | None = None
    if name == "mlp":
        history = pd.read_csv(MLP_HISTORY_PATH)["loss"].tolist()
        artifacts.append(MLP_HISTORY_PATH)
        if MLP_ONNX_PATH.exists():
            onnx_model = MLP_ONNX_PATH

    with tempfile.TemporaryDirectory() as folder:
        plot = Path(folder) / f"parity_{name}.png"
        predicted = np.asarray(model.predict(test[list(ROLES)]), dtype=float)
        save_parity_plot(
            test["yield"].to_numpy(),
            predicted,
            plot,
            title=f"{name}: RMSE {metrics['rmse']:.1f}%, R² {metrics['r2']:.3f}",
        )
        return tracking.log_run(
            model_name=name,
            params=params,
            metrics=metrics,
            tags=tags,
            history=history,
            artifacts=[*artifacts, plot],
            onnx_model=onnx_model,
        )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained model.")
    parser.add_argument("model", choices=sorted(MODELS))
    args = parser.parse_args(argv)

    model_path, metrics_path = MODELS[args.model]
    params = load_params("evaluate")
    model = load_model(args.model, model_path)
    test = read_table(TEST_PATH)

    metrics = evaluate(model, test, top_fraction=params["top_fraction"])

    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(f"{args.model}: {json.dumps(metrics)}")

    if tracking.tracking_enabled():
        run_id = track_evaluation(
            args.model, model, test, metrics, model_path, metrics_path
        )
        print(f"Recorded MLflow run {run_id}")


if __name__ == "__main__":
    main()
