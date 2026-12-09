"""Tests of the HTTP service, through FastAPI's test client, without Docker."""

import hashlib
from importlib import metadata
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from hte_lab import service
from hte_lab.pipeline import build_model
from hte_lab.pipeline.config import MLP_ONNX_PATH, TEST_PATH, read_table
from hte_lab.reagents import ROLES, ReagentCatalog
from hte_lab.serving import OnnxYieldModel

pytestmark = pytest.mark.integration

GOOD = {
    "aryl_halide": "1-iodo-4-methoxybenzene",
    "ligand": "AdBrettPhos",
    "base": "MTBD",
    "additive": "5-phenylisoxazole",
}


@pytest.fixture
def client(project_dir: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    """A client of a service that looks for the model in the temporary project."""
    monkeypatch.setenv("HTE_LAB_MODEL_PATH", str(project_dir / MLP_ONNX_PATH))
    monkeypatch.setattr(service, "_models", {})
    return TestClient(service.app)


@pytest.fixture
def served(client: TestClient) -> TestClient:
    """The same client once the training job has built a model."""
    build_model.main()
    return client


def test_without_a_model_the_service_is_unavailable(client: TestClient) -> None:
    health = client.get("/health")
    assert health.status_code == 503
    assert health.json()["status"] == "unavailable"
    assert "Mount the models folder" in health.json()["error"]

    answer = client.post("/predict", json={"reactions": [GOOD]})
    assert answer.status_code == 503


def test_a_model_mounted_later_is_picked_up(client: TestClient) -> None:
    assert client.get("/health").status_code == 503
    build_model.main()  # the graph appears while the service runs
    assert client.get("/health").status_code == 200


def test_health_describes_the_model(served: TestClient) -> None:
    health = served.get("/health")
    assert health.status_code == 200
    body = health.json()
    assert body["status"] == "ok"
    assert body["version"] == metadata.version("hte-lab")
    assert body["n_features"] == 45
    assert body["providers"] == ["CPUExecutionProvider"]
    digest = hashlib.sha256(MLP_ONNX_PATH.read_bytes()).hexdigest()
    assert body["model_sha256"] == digest[:12]


def test_liveness_does_not_depend_on_the_model(client: TestClient) -> None:
    assert client.get("/health").status_code == 503  # not ready: no model
    live = client.get("/live")
    assert live.status_code == 200  # but alive: nothing to restart
    assert live.json()["status"] == "alive"


def test_reagents_lists_names_by_role(served: TestClient) -> None:
    names = served.get("/reagents").json()
    assert list(names) == list(ROLES)
    assert "AdBrettPhos" in names["ligand"]


def test_predictions_match_the_model(served: TestClient) -> None:
    test = read_table(TEST_PATH)[list(ROLES)].head(20)
    answer = served.post("/predict", json={"reactions": test.to_dict("records")})

    assert answer.status_code == 200
    body = answer.json()
    assert body["n_reactions"] == 20
    expected = OnnxYieldModel(MLP_ONNX_PATH, ReagentCatalog.default()).predict(test)
    assert np.allclose(body["yields"], expected, atol=1e-4)
    assert all(0 <= value <= 100 for value in body["yields"])


def test_names_ignore_case_and_spacing(served: TestClient) -> None:
    sloppy = {**GOOD, "ligand": "  adbrettphos ", "base": "mtbd"}
    one = served.post("/predict", json={"reactions": [GOOD]}).json()
    two = served.post("/predict", json={"reactions": [sloppy]}).json()
    assert one["yields"] == two["yields"]


def test_unknown_reagent_is_a_client_error(served: TestClient) -> None:
    answer = served.post("/predict", json={"reactions": [{**GOOD, "ligand": "XPhoz"}]})
    assert answer.status_code == 422
    assert "unknown ligand: 'XPhoz'" in answer.json()["detail"]
    assert "/reagents" in answer.json()["detail"]


@pytest.mark.parametrize(
    "body",
    [
        {"reactions": []},
        {"reactions": [{"aryl_halide": "2-bromopyridine"}]},
        {"reaction": [GOOD]},
    ],
    ids=["empty batch", "missing reagents", "wrong field"],
)
def test_malformed_requests_are_rejected(served: TestClient, body: dict) -> None:
    assert served.post("/predict", json=body).status_code == 422


def test_docs_show_the_package_version(client: TestClient) -> None:
    info = client.get("/openapi.json").json()["info"]
    assert info["version"] == metadata.version("hte-lab")
