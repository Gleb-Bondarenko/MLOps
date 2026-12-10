"""Checks of the Kubernetes manifests that need no cluster."""

from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
K8S = ROOT / "k8s"

pytestmark = pytest.mark.unit


def load(name: str) -> dict:
    return yaml.safe_load((K8S / name).read_text(encoding="utf-8"))


def load_all(name: str) -> dict[str, dict]:
    """Every object of a multi-document file, by kind."""
    text = (K8S / name).read_text(encoding="utf-8")
    return {doc["kind"]: doc for doc in yaml.safe_load_all(text)}


def quantity(value: str) -> float:
    """CPU in cores or memory in MiB, from Kubernetes notation."""
    units = {"m": 0.001, "Mi": 1, "Gi": 1024}
    for suffix, factor in units.items():
        if value.endswith(suffix):
            return float(value.removesuffix(suffix)) * factor
    return float(value)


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
    (mount,) = container["volumeMounts"]
    assert mount["readOnly"] is True
    (source,) = container["envFrom"]
    for environment in ("stage", "production"):
        config = load(f"config/{environment}.yaml")
        assert config["metadata"]["name"] == source["configMapRef"]["name"]
        path = config["data"]["HTE_LAB_MODEL_PATH"]
        assert path.startswith(mount["mountPath"] + "/"), environment
    (volume,) = deployment["spec"]["template"]["spec"]["volumes"]
    assert volume["name"] == mount["name"]
    claim = load("storage/models-pvc.yaml")["metadata"]["name"]
    assert volume["persistentVolumeClaim"] == {"claimName": claim, "readOnly": True}


def test_environments_set_the_same_keys() -> None:
    stage = load("config/stage.yaml")["data"]
    production = load("config/production.yaml")["data"]
    assert stage.keys() == production.keys()
    assert all(isinstance(value, str) for value in stage.values())


def test_the_key_is_referenced_never_stored(container: dict) -> None:
    (item,) = [e for e in container["env"] if e["name"] == "HTE_LAB_API_KEY"]
    assert "value" not in item
    assert item["valueFrom"]["secretKeyRef"]["name"] == "hte-lab-api"
    for path in K8S.rglob("*.yaml"):
        for doc in yaml.safe_load_all(path.read_text(encoding="utf-8")):
            assert doc.get("kind") != "Secret", path


def test_rollout_patch_changes_only_the_model_version(container: dict) -> None:
    patch = load("rollout/model-v2.yaml")["spec"]["template"]["spec"]
    (patched,) = patch["containers"]
    (mount,) = patched["volumeMounts"]
    (current,) = container["volumeMounts"]
    assert patched["name"] == container["name"]
    assert mount["mountPath"] == current["mountPath"]  # the key it merges on
    assert mount["subPath"] != current["subPath"]


def test_a_rollout_fits_the_quota(deployment: dict, container: dict) -> None:
    hard = load_all("quota.yaml")["ResourceQuota"]["spec"]["hard"]
    surge = deployment["spec"]["strategy"]["rollingUpdate"]["maxSurge"]
    pods = deployment["spec"]["replicas"] + surge
    assert pods < int(hard["pods"])  # with room for a helper pod
    for kind in ("requests", "limits"):
        for resource in ("cpu", "memory"):
            used = pods * quantity(container["resources"][kind][resource])
            assert used < quantity(hard[f"{kind}.{resource}"]), (kind, resource)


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
