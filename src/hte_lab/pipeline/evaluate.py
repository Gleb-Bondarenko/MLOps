"""Stage 3: measure the baseline on the test set.

Besides the usual regression errors, the stage reports a campaign-style
metric: if we ran only the test reactions the model ranks in its top 10%,
what share of the truly best 10% would we find?
"""

import json
import math
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from hte_lab.metrics import top_fraction_recall
from hte_lab.pipeline.config import METRICS_PATH, MODEL_PATH, TEST_PATH, load_params
from hte_lab.reagents import ROLES


def evaluate(model: Any, test: pd.DataFrame, top_fraction: float) -> dict[str, float]:
    """Regression errors and top-fraction recall of a model on a test table."""
    actual = test["yield"].to_numpy()
    predicted = model.predict(test[list(ROLES)])

    n_picked = math.ceil(top_fraction * len(test))
    picked = np.argsort(-predicted, kind="stable")[:n_picked]
    recall = top_fraction_recall(actual.tolist(), picked.tolist(), top_fraction)

    return {
        "rmse": round(float(root_mean_squared_error(actual, predicted)), 4),
        "mae": round(float(mean_absolute_error(actual, predicted)), 4),
        "r2": round(float(r2_score(actual, predicted)), 4),
        "top_recall": round(recall, 4),
    }


def main() -> None:
    params = load_params("evaluate")
    model = joblib.load(MODEL_PATH)
    test = pd.read_csv(TEST_PATH)

    metrics = evaluate(model, test, top_fraction=params["top_fraction"])

    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
