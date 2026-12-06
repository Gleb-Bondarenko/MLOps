"""File locations and parameters shared by the pipeline stages.

Paths are relative to the repository root, where DVC runs every stage.
They must match the deps and outs declared in dvc.yaml.
"""

from pathlib import Path
from typing import Any

import pandas as pd
import yaml

PARAMS_PATH = Path("params.yaml")

PLATES_DIR = Path("data/plates")
PREPARED_DIR = Path("data/prepared")
TRAIN_PATH = PREPARED_DIR / "train.csv"
TEST_PATH = PREPARED_DIR / "test.csv"
SUMMARY_PATH = PREPARED_DIR / "summary.json"

BASELINE_MODEL_PATH = Path("models/baseline.joblib")
BASELINE_METRICS_PATH = Path("metrics/baseline.json")

MLP_MODEL_PATH = Path("models/mlp.pt")
MLP_METRICS_PATH = Path("metrics/mlp.json")
MLP_HISTORY_PATH = Path("metrics/mlp_training.csv")


def load_params(section: str, path: Path = PARAMS_PATH) -> dict[str, Any]:
    """Read one section of params.yaml, e.g. ``load_params("train")``."""
    with open(path, encoding="utf-8") as file:
        params = yaml.safe_load(file)
    return params[section]


def read_table(path: Path) -> pd.DataFrame:
    """Read a CSV file with exact float parsing.

    ``round_trip`` parses every number to exactly the float it was written
    from, so the tables, and the DVC hashes of everything built from them, do
    not depend on the pandas version.
    """
    return pd.read_csv(path, float_precision="round_trip")