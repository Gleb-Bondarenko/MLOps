"""Yield predictions from the exported ONNX model, without PyTorch.

A service predicts; it does not train. It needs the reagent encoder to turn
reactions into features and ONNX Runtime to run the graph, and nothing from
PyTorch, so this module must never import torch. The feature order is read
from the model file itself: a model and a reagent catalog that disagree are
caught before the first prediction, not after a wrong one.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd

from hte_lab.features import ReagentEncoder
from hte_lab.reagents import ReagentCatalog

INPUT_NAME = "features"
OUTPUT_NAME = "yield_percent"
FEATURES_KEY = "feature_names"


class OnnxYieldModel:
    """An exported yield model, run by ONNX Runtime on the CPU.

    ``sha256`` identifies the graph's bytes, so a service can report which
    model version it answers with.
    """

    def __init__(self, path: Path, catalog: ReagentCatalog) -> None:
        """Open the graph and check it against the reagent catalog.

        Raises:
            ValueError: If the file does not record its feature order, or
                expects other reagents than the catalog has.
        """
        self.path = Path(path)
        # Opened by path, not from bytes: MLflow stores the weights next to the
        # graph as external data, which ONNX Runtime finds relative to the path.
        self.session = ort.InferenceSession(
            str(self.path), providers=["CPUExecutionProvider"]
        )
        self.sha256 = hashlib.sha256(self.path.read_bytes()).hexdigest()

        metadata = self.session.get_modelmeta().custom_metadata_map
        if FEATURES_KEY not in metadata:
            raise ValueError(f"{self.path} does not record its feature order")
        self.feature_names: list[str] = json.loads(metadata[FEATURES_KEY])
        self.encoder = ReagentEncoder(catalog)
        if self.encoder.feature_names != self.feature_names:
            raise ValueError(
                f"{self.path} expects other reagents than the catalog provides"
            )

    def predict_features(self, features: np.ndarray) -> np.ndarray:
        """Yields in percent for a float array of shape (reactions, features)."""
        (output,) = self.session.run(
            [OUTPUT_NAME], {INPUT_NAME: np.asarray(features, dtype=np.float32)}
        )
        return np.asarray(output, dtype=float).reshape(-1)

    def predict(self, reactions: pd.DataFrame) -> np.ndarray:
        """Yields in percent for a table with one column per reagent role."""
        return self.predict_features(self.encoder.encode(reactions))
