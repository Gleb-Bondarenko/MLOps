"""Checks of compose.yaml that need no Docker: wiring, order and mounts."""

from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def services() -> dict:
    compose = yaml.safe_load((ROOT / "compose.yaml").read_text(encoding="utf-8"))
    return compose["services"]


def test_lab_has_three_services(services: dict) -> None:
    assert set(services) == {"mlflow", "train", "serve"}


def test_built_images_use_existing_dockerfiles(services: dict) -> None:
    for name in ("train", "serve"):
        build = services[name]["build"]
        assert (ROOT / build["context"] / build["dockerfile"]).is_file(), name


def test_services_start_in_order(services: dict) -> None:
    assert services["train"]["depends_on"]["mlflow"]["condition"] == "service_healthy"
    assert services["serve"]["depends_on"]["train"]["condition"] == (
        "service_completed_successfully"
    )


def test_training_logs_to_the_mlflow_service(services: dict) -> None:
    environment = services["train"]["environment"]
    assert environment["MLFLOW_TRACKING_URI"] == "http://mlflow:5000"
    assert environment["HTE_LAB_TRACKING"] == "on"


def test_service_reads_the_trained_model_read_only(services: dict) -> None:
    assert "models:/work/models" in services["train"]["volumes"]
    assert "models:/models:ro" in services["serve"]["volumes"]


def test_ports_are_published_on_localhost_only(services: dict) -> None:
    for name in ("mlflow", "serve"):
        assert all(port.startswith("127.0.0.1:") for port in services[name]["ports"])
