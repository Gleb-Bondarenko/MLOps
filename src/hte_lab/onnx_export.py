"""Export the yield MLP to ONNX and check that both give the same yields.

ONNX is a framework-neutral file format for a computation graph. Exported
once, the model runs in ONNX Runtime, so a prediction service does not need
PyTorch, which is several times larger than the runtime.

The graph includes the last step of ``predict_yields``: the network's output
is scaled to percent and clipped to 0-100%, so the file answers in the same
units as the PyTorch model. The batch axis is dynamic: one file serves one
reaction or a whole plate.
"""

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
import onnx
import pandas as pd
import torch
from torch import nn

from hte_lab.model import YIELD_SCALE, MLPYieldModel
from hte_lab.serving import FEATURES_KEY, INPUT_NAME, OUTPUT_NAME

PARITY_ATOL = 1e-3  # percent of yield
EXAMPLE_BATCH = 8


class YieldPercent(nn.Module):
    """The network plus the output step of predict_yields: percent, 0-100."""

    def __init__(self, network: nn.Module) -> None:
        super().__init__()
        self.network = network

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return torch.clamp(self.network(features) * YIELD_SCALE, 0.0, 100.0)


def export_onnx(model: MLPYieldModel, path: Path) -> None:
    """Write the model as an ONNX graph with a dynamic batch axis.

    The feature order goes into the file's metadata, so a service can encode
    reactions the way the model expects without the training code.
    """
    module = YieldPercent(model.network).eval()
    example = torch.zeros(EXAMPLE_BATCH, model.encoder.n_features)
    program = torch.onnx.export(
        module,
        (example,),
        dynamo=True,
        verbose=False,
        input_names=[INPUT_NAME],
        output_names=[OUTPUT_NAME],
        dynamic_shapes=({0: torch.export.Dim("batch")},),
    )
    if program is None:  # only the deprecated TorchScript exporter returns None
        raise RuntimeError("torch.onnx.export did not return an ONNX program")
    proto = program.model_proto
    onnx.helper.set_model_props(
        proto,
        {
            FEATURES_KEY: json.dumps(model.encoder.feature_names),
            "yield_unit": "percent, clipped to 0-100",
        },
    )
    onnx.checker.check_model(proto)
    path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(proto, str(path))


def opset_version(path: Path) -> int:
    """Version of the standard ONNX operator set the graph is written in."""
    model = onnx.load(str(path))
    return next(entry.version for entry in model.opset_import if entry.domain == "")


class Predictor(Protocol):
    def predict(self, reactions: pd.DataFrame) -> np.ndarray: ...


@dataclass(frozen=True)
class Parity:
    """How closely two implementations of one model agree, in percent yield."""

    rows: int
    max_abs_diff: float
    mean_abs_diff: float
    atol: float

    @property
    def passed(self) -> bool:
        return self.max_abs_diff <= self.atol

    def to_dict(self) -> dict[str, float | int | bool]:
        return {**asdict(self), "passed": self.passed}


def check_parity(
    reference: Predictor,
    candidate: Predictor,
    reactions: pd.DataFrame,
    atol: float = PARITY_ATOL,
) -> Parity:
    """Compare the yields of two models on the same reactions."""
    difference = np.abs(
        np.asarray(reference.predict(reactions), dtype=float)
        - np.asarray(candidate.predict(reactions), dtype=float)
    )
    return Parity(
        rows=len(reactions),
        max_abs_diff=float(difference.max()),
        mean_abs_diff=float(difference.mean()),
        atol=atol,
    )
