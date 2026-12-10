"""The service's settings from the environment: the API key and the batch limit.

None of these checks needs a model: the key is checked and the batch is
counted before the graph is opened, so a request that passes both gates
reaches the model and, without one, gets 503.
"""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from hte_lab import service

pytestmark = pytest.mark.unit

REACTION = {
    "aryl_halide": "1-iodo-4-methoxybenzene",
    "ligand": "AdBrettPhos",
    "base": "MTBD",
    "additive": "5-phenylisoxazole",
}
KEY = "test-key-not-a-secret"


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    """A service with no model at its path."""
    monkeypatch.setenv("HTE_LAB_MODEL_PATH", str(tmp_path / "mlp.onnx"))
    monkeypatch.setattr(service, "_models", {})
    return TestClient(service.app)


def predict(client: TestClient, n: int = 1, **headers: str):
    return client.post("/predict", json={"reactions": [REACTION] * n}, headers=headers)


def test_without_a_key_predict_is_open(client: TestClient) -> None:
    assert predict(client).status_code == 503  # past the gate, no model


def test_with_a_key_predict_needs_the_same_value(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HTE_LAB_API_KEY", KEY)
    missing = predict(client)
    assert missing.status_code == 401
    assert missing.headers["WWW-Authenticate"] == "ApiKey"
    assert predict(client, **{"X-API-Key": "wrong"}).status_code == 401
    assert predict(client, **{"X-API-Key": KEY}).status_code == 503


def test_health_stays_open_and_never_shows_the_key(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HTE_LAB_API_KEY", KEY)
    assert client.get("/live").status_code == 200
    health = client.get("/health")
    assert health.status_code == 503  # no model, but not 401
    assert KEY not in health.text


def test_a_batch_above_the_limit_is_refused(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HTE_LAB_MAX_REACTIONS", "2")
    assert predict(client, n=2).status_code == 503  # within the limit
    too_many = predict(client, n=3)
    assert too_many.status_code == 413
    assert "at most 2" in too_many.json()["detail"]


@pytest.mark.parametrize(
    ("value", "expected"),
    [("", service.MAX_REACTIONS), ("100", 100), ("50000", service.MAX_REACTIONS)],
)
def test_limit_defaults_to_and_never_exceeds_the_api_ceiling(
    monkeypatch: pytest.MonkeyPatch, value: str, expected: int
) -> None:
    monkeypatch.setenv("HTE_LAB_MAX_REACTIONS", value)
    assert service.max_reactions() == expected


@pytest.mark.parametrize("value", ["0", "-5", "many", "1.5"])
def test_a_broken_limit_makes_the_replica_unready(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    monkeypatch.setenv("HTE_LAB_MAX_REACTIONS", value)
    health = client.get("/health")
    assert health.status_code == 503
    assert "HTE_LAB_MAX_REACTIONS" in health.json()["error"]
    assert predict(client).status_code == 503
