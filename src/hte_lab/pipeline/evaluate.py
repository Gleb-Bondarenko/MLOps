"""Stage: measure a trained model on the test set.

Run as ``python -m hte_lab.pipeline.evaluate baseline`` or ``... mlp``.

Besides the usual regression errors, the stage reports a campaign-style
metric: if we ran only the test reactions the model ranks in its top 10%,
what share of the truly best 10% would we find?
"""

import argparse
import json
import math
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from hte_lab.metrics import top_fraction_recall
from hte_lab.pipeline.config import (
    BASELINE_METRICS_PATH,
    BASELINE_MODEL_PATH,
    MLP_METRICS_PATH,
    MLP_MODEL_PATH,
    TEST_PATH,
    load_params,
    read_table,
)
from hte_lab.reagents import ROLES, ReagentCatalog

# model name -> (model file, metrics file)
MODELS: dict[str, tuple[Path, Path]] = {
    "baseline": (BASELINE_MODEL_PATH, BASELINE_METRICS_PATH),
    "mlp": (MLP_MODEL_PATH, MLP_METRICS_PATH),
}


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


if __name__ == "__main__":
    main()
