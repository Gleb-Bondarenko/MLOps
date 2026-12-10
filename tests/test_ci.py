"""Checks of the CI workflow that need no GitHub."""

import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github" / "workflows" / "ci.yml"

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def workflow() -> dict:
    return yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))


def steps(workflow: dict) -> list[dict]:
    return [step for job in workflow["jobs"].values() for step in job["steps"]]


def test_runs_on_pull_requests_and_on_the_long_lived_branches(workflow: dict) -> None:
    # YAML 1.1 reads a bare "on" as the boolean True, and PyYAML follows it.
    triggers = workflow[True]
    assert "pull_request" in triggers
    assert set(triggers["push"]["branches"]) == {"main", "develop"}


def test_dependencies_come_from_the_lock_file(workflow: dict) -> None:
    commands = [step.get("run", "") for step in steps(workflow)]
    assert any("uv lock --check" in command for command in commands)
    syncs = [command for command in commands if "uv sync" in command]
    assert syncs and all("--locked" in command for command in syncs)


def test_uv_matches_the_docker_images(workflow: dict) -> None:
    dockerfile = (ROOT / "docker" / "serve.Dockerfile").read_text(encoding="utf-8")
    image = re.search(r"ARG UV_VERSION=(\S+)", dockerfile)
    assert image is not None
    assert workflow["env"]["UV_VERSION"] == f"{image.group(1)}.x"


def test_secrets_reach_steps_only_through_env(workflow: dict) -> None:
    assert workflow["permissions"] == {"contents": "read"}
    for step in steps(workflow):
        assert "secrets." not in step.get("run", ""), step.get("name")
        assert "secrets." not in str(step.get("with", {})), step.get("name")
