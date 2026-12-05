"""File locations and parameters shared by the pipeline stages.

Paths are relative to the repository root, where DVC runs every stage.
They must match the deps and outs declared in dvc.yaml.
"""

from pathlib import Path
from typing import Any

import yaml

PARAMS_PATH = Path("params.yaml")

PLATES_DIR = Path("data/plates")
PREPARED_DIR = Path("data/prepared")
TRAIN_PATH = PREPARED_DIR / "train.csv"
TEST_PATH = PREPARED_DIR / "test.csv"
SUMMARY_PATH = PREPARED_DIR / "summary.json"

MODEL_PATH = Path("models/baseline.joblib")
METRICS_PATH = Path("metrics/baseline.json")


def load_params(section: str, path: Path = PARAMS_PATH) -> dict[str, Any]:
    """Read one section of params.yaml, e.g. ``load_params("train")``."""
    with open(path, encoding="utf-8") as file:
        params = yaml.safe_load(file)
    return params[section]
