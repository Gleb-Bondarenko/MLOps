"""HTTP service that predicts Buchwald-Hartwig yields from reagent names.

A client sends reactions as the four reagents by name; the service encodes
them with the catalog and runs the exported ONNX graph with ONNX Runtime.
It imports neither PyTorch nor MLflow, so its container stays small.

The model is not part of the code: the service reads the graph from
``HTE_LAB_MODEL_PATH`` (``/models/mlp.onnx`` by default), which a container
gets as a read-only volume. One image then serves any version the registry
promotes. Until a graph is there, the service stays up and answers 503 with
what to fix; a load that failed is retried on the next request.

Run with ``uvicorn hte_lab.service:app``.
"""

import os
from functools import cache
from importlib import metadata
from pathlib import Path
from typing import Annotated

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from hte_lab.reagents import ROLES, ReagentCatalog
from hte_lab.serving import OnnxYieldModel

DEFAULT_MODEL_PATH = "/models/mlp.onnx"
VERSION = metadata.version("hte-lab")
MAX_REACTIONS = 10_000


class Reaction(BaseModel):
    """One reaction: a reagent of each role, by name, as in the catalog."""

    aryl_halide: str = Field(examples=["1-iodo-4-methoxybenzene"])
    ligand: str = Field(examples=["AdBrettPhos"])
    base: str = Field(examples=["MTBD"])
    additive: str = Field(examples=["5-phenylisoxazole"])


class PredictRequest(BaseModel):
    reactions: Annotated[list[Reaction], Field(min_length=1, max_length=MAX_REACTIONS)]


class PredictResponse(BaseModel):
    yields: list[float] = Field(description="predicted yields, percent, 0-100")
    n_reactions: int


def model_path() -> Path:
    return Path(os.environ.get("HTE_LAB_MODEL_PATH", DEFAULT_MODEL_PATH))


@cache
def catalog() -> ReagentCatalog:
    return ReagentCatalog.default()


_models: dict[Path, OnnxYieldModel] = {}


def load_model() -> OnnxYieldModel:
    """The model at the configured path, opened once and then reused.

    Opening a graph parses it and plans its execution, which costs far more
    than a prediction, so it happens once per path. Only successful loads are
    kept: a graph mounted after start-up is picked up by the next request.

    Raises:
        FileNotFoundError: If there is no graph at the path.
    """
    path = model_path()
    if path not in _models:
        if not path.is_file():
            raise FileNotFoundError(
                f"No ONNX graph at {path}. Mount the models folder read-only, "
                f"e.g. -v <project>/models:/models:ro, or set HTE_LAB_MODEL_PATH."
            )
        _models[path] = OnnxYieldModel(path, catalog())
    return _models[path]


app = FastAPI(
    title="HTE Lab yield service",
    description="Yields of Pd-catalysed Buchwald-Hartwig C-N couplings.",
    version=VERSION,
)


@app.get("/live")
def live() -> dict[str, str]:
    """Liveness: the process answers requests.

    It says nothing about the model on purpose. An orchestrator restarts a
    container whose liveness check fails; a service waiting for its model is
    not broken, and restarting it would not bring the model.
    """
    return {"status": "alive", "version": VERSION}


@app.get("/health")
def health() -> JSONResponse:
    """Readiness: 200 with the model being served, or 503 without one.

    ``model_sha256`` names the graph by its bytes, so during a rollout each
    answer shows which model version the replica serves.
    """
    try:
        model = load_model()
    except (FileNotFoundError, ValueError) as error:
        return JSONResponse(
            status_code=503,
            content={
                "status": "unavailable",
                "version": VERSION,
                "model_path": str(model_path()),
                "error": str(error),
            },
        )
    return JSONResponse(
        {
            "status": "ok",
            "version": VERSION,
            "model_path": str(model.path),
            "model_sha256": model.sha256[:12],
            "n_features": len(model.feature_names),
            "providers": model.session.get_providers(),
        }
    )


@app.get("/reagents")
def reagents() -> dict[str, list[str]]:
    """The names the service accepts, by role."""
    return {role: catalog().names(role) for role in ROLES}


@app.post("/predict")
def predict(request: PredictRequest) -> PredictResponse:
    """Predicted yields of a batch of reactions, in the order given."""
    try:
        model = load_model()
    except (FileNotFoundError, ValueError) as error:
        raise HTTPException(status_code=503, detail=str(error)) from error

    table = pd.DataFrame([reaction.model_dump() for reaction in request.reactions])
    try:
        yields = model.predict(table[list(ROLES)])
    except KeyError as error:
        raise HTTPException(
            status_code=422,
            detail=f"{error.args[0]}; GET /reagents lists the accepted names",
        ) from error
    return PredictResponse(
        yields=[round(float(value), 4) for value in yields],
        n_reactions=len(yields),
    )
