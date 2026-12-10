"""Checks of the Kubernetes manifests that need no cluster."""

from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
K8S = ROOT / "k8s"

pytestmark = pytest.mark.unit


def load(name: str) -> dict:
    return yaml.safe_load((K8S / name).read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def deployment() -> dict:
    return load("deployment.yaml")


@pytest.fixture(scope="module")
def container(deployment: dict) -> dict:
    (only,) = deployment["spec"]["template"]["spec"]["containers"]
    return only


def test_service_selects_the_deployment_pods(deployment: dict) -> None:
    labels = deployment["spec"]["template"]["metadata"]["labels"]
    assert deployment["spec"]["selector"]["matchLabels"].items() <= labels.items()
    for name in ("service.yaml", "service-production.yaml"):
        assert load(name)["spec"]["selector"].items() <= labels.items(), name


def test_rollout_never_drops_below_the_replica_count(deployment: dict) -> None:
    strategy = deployment["spec"]["strategy"]
    assert strategy["type"] == "RollingUpdate"
    assert strategy["rollingUpdate"]["maxUnavailable"] == 0
    assert deployment["spec"]["replicas"] >= 2


def test_readiness_needs_the_model_but_liveness_does_not(container: dict) -> None:
    assert container["readinessProbe"]["httpGet"]["path"] == "/health"
    assert container["livenessProbe"]["httpGet"]["path"] == "/live"


def test_pod_leaves_the_service_before_it_stops(
    deployment: dict, container: dict
) -> None:
    pause = container["lifecycle"]["preStop"]["sleep"]["seconds"]
    grace = deployment["spec"]["template"]["spec"].get(
        "terminationGracePeriodSeconds", 30
    )
    assert 0 < pause < grace


def test_image_is_pinned_and_loaded_into_the_nodes(container: dict) -> None:
    image = container["image"]
    assert ":" in image and not image.endswith(":latest")
    assert container["imagePullPolicy"] == "IfNotPresent"


def test_model_is_mounted_where_the_service_reads_it(
    deployment: dict, container: dict
) -> None:
    env = {item["name"]: item["value"] for item in container["env"]}
    (mount,) = container["volumeMounts"]
    assert mount["readOnly"] is True
    assert env["HTE_LAB_MODEL_PATH"].startswith(mount["mountPath"] + "/")
    (volume,) = deployment["spec"]["template"]["spec"]["volumes"]
    assert volume["name"] == mount["name"]


def test_rollout_patch_changes_only_the_model_volume(deployment: dict) -> None:
    patch = load("rollout/model-v2.yaml")["spec"]["template"]["spec"]
    (volume,) = patch["volumes"]
    current = deployment["spec"]["template"]["spec"]["volumes"][0]
    assert volume["name"] == current["name"]
    assert volume["configMap"]["name"] != current["configMap"]["name"]


def test_runs_unprivileged_with_resource_limits(
    deployment: dict, container: dict
) -> None:
    assert deployment["spec"]["template"]["spec"]["securityContext"]["runAsNonRoot"]
    assert container["securityContext"]["allowPrivilegeEscalation"] is False
    assert {"cpu", "memory"} <= container["resources"]["limits"].keys()
    assert {"cpu", "memory"} <= container["resources"]["requests"].keys()


def test_node_ports_are_published_by_kind() -> None:
    (control_plane,) = [
        node
        for node in load("kind-config.yaml")["nodes"]
        if node["role"] == "control-plane"
    ]
    published = {m["containerPort"] for m in control_plane["extraPortMappings"]}
    ports = [
        load(name)["spec"]["ports"][0]["nodePort"]
        for name in ("service.yaml", "service-production.yaml")
    ]
    assert set(ports) <= published
    assert len(set(ports)) == 2  # a node port belongs to the nodes, not a namespace


def test_every_node_runs_the_same_pinned_kubernetes() -> None:
    images = {node["image"] for node in load("kind-config.yaml")["nodes"]}
    (image,) = images
    assert "@sha256:" in image
