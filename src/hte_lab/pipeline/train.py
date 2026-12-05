"""Stage 2: train the baseline yield model.

The baseline is an additive model: every reagent adds a fixed amount to the
yield, learned by ridge regression on one-hot encoded reagent names. It cannot
capture interactions such as "this ligand works well only with aryl iodides",
which is exactly what later, stronger models will be measured against.
"""

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from hte_lab.pipeline.config import MODEL_PATH, TRAIN_PATH, load_params
from hte_lab.reagents import ROLES


def build_model(alpha: float) -> Pipeline:
    """One-hot encoding of the four reagents followed by ridge regression."""
    encoder = ColumnTransformer(
        [("reagents", OneHotEncoder(handle_unknown="ignore"), list(ROLES))]
    )
    return Pipeline([("encode", encoder), ("ridge", Ridge(alpha=alpha))])


def main() -> None:
    params = load_params("train")
    train = pd.read_csv(TRAIN_PATH)

    model = build_model(alpha=params["alpha"])
    model.fit(train[list(ROLES)], train["yield"])

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"Trained on {len(train)} reactions -> {MODEL_PATH}")


if __name__ == "__main__":
    main()
