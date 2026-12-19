"""Checks of the Helm chart: it renders the same service as the plain
manifests in k8s/, with each environment's values, and refuses bad values.

They need the helm binary but no cluster. Without helm they are skipped,
unless HTE_LAB_REQUIRE_HELM is set, as in the CI job for the chart, where a
missing helm must fail the run rather than pass it silently.
"""

import os
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
CHART = ROOT / "charts" / "hte-lab"
K8S = ROOT / "k8s"
HELM = shutil.which("helm")

if HELM is None and os.environ.get("HTE_LAB_REQUIRE_HELM"):
    pytest.fail("helm is not on PATH", pytrace=False)

pytestmark = [
    pytest.mark.unit,
    pytest.mark.skipif(HELM is None, reason="helm is not on PATH"),
]

ENVIRONMENTS = {
    "stage": ("values-stage.yaml", "service.yaml", "config/stage.yaml"),
    "production": (
        "values-production.yaml",
        "service-production.yaml",
        "config/production.yaml",
    ),
}


def helm(*args: str) -> subprocess.CompletedProcess[str]:
    assert HELM is not None
    return subprocess.run(
        [HELM, *args], capture_output=True, text=True, encoding="utf-8", check=False
    )


def render(environment: str, *sets: str) -> dict[tuple[str, str], dict]:
    """Objects of the chart as helm would install them, by kind and name."""
    values = ENVIRONMENTS[environment][0]
    args = ["template", "hte-lab", str(CHART), "--namespace", environment]
    args += ["-f", str(CHART / values)]
    for assignment in sets:
        args += ["--set", assignment]
    result = helm(*args)
    assert result.returncode == 0, result.stderr
    docs = [doc for doc in yaml.safe_load_all(result.stdout) if doc]
    return {(doc["kind"], doc["metadata"]["name"]): doc for doc in docs}


def plain(name: str) -> dict:
    return yaml.safe_load((K8S / name).read_text(encoding="utf-8"))


def plain_all(name: str) -> dict[str, dict]:
    text = (K8S / name).read_text(encoding="utf-8")
    return {doc["kind"]: doc for doc in yaml.safe_load_all(text)}


def pod_template(objects: dict[tuple[str, str], dict]) -> dict:
    return objects["Deployment", "hte-lab-serve"]["spec"]["template"]


@pytest.mark.parametrize("values", ["values-stage.yaml", "values-production.yaml"])
def test_lint_passes_with_each_environment(values: str) -> None:
    result = helm("lint", "--strict", str(CHART), "-f", str(CHART / values))
    assert result.returncode == 0, result.stdout + result.stderr


def test_objects_keep_the_names_of_the_plain_manifests() -> None:
    names = {key for key in render("stage") if key[0] != "Pod"}
    assert names == {
        ("ConfigMap", "hte-lab-config"),
        ("Deployment", "hte-lab-serve"),
        ("Service", "hte-lab-serve"),
        ("ResourceQuota", "hte-lab-quota"),
        ("LimitRange", "hte-lab-limits"),
    }


def test_the_key_and_the_models_stay_outside_the_chart() -> None:
    # Created once with kubectl; helm uninstall must never delete them.
    kinds = {kind for kind, _ in render("stage")}
    assert not kinds & {"Secret", "PersistentVolumeClaim"}


@pytest.mark.parametrize("environment", ENVIRONMENTS)
def test_deployment_is_the_one_in_k8s(environment: str) -> None:
    chart = render(environment)["Deployment", "hte-lab-serve"]["spec"]
    reference = plain("deployment.yaml")["spec"]
    assert chart["selector"] == reference["selector"]
    assert chart["strategy"] == reference["strategy"]
    assert chart["replicas"] == reference["replicas"]
    for key in ("containers", "volumes", "securityContext"):
        assert chart["template"]["spec"][key] == reference["template"]["spec"][key], key


@pytest.mark.parametrize("environment", ENVIRONMENTS)
def test_service_and_settings_are_the_environment_ones(environment: str) -> None:
    _, service, config = ENVIRONMENTS[environment]
    objects = render(environment)
    assert objects["Service", "hte-lab-serve"]["spec"] == plain(service)["spec"]
    assert objects["ConfigMap", "hte-lab-config"]["data"] == plain(config)["data"]


def test_quota_is_the_one_in_k8s() -> None:
    objects = render("stage")
    reference = plain_all("quota.yaml")
    assert (
        objects["ResourceQuota", "hte-lab-quota"]["spec"]
        == reference["ResourceQuota"]["spec"]
    )
    assert (
        objects["LimitRange", "hte-lab-limits"]["spec"]
        == reference["LimitRange"]["spec"]
    )


def test_model_version_picks_the_folder_of_the_volume() -> None:
    template = pod_template(render("stage", "model.version=v2"))
    (container,) = template["spec"]["containers"]
    assert container["volumeMounts"][0]["subPath"] == "v2"
    assert template["metadata"]["annotations"]["hte-lab/model"] == "v2"


def test_a_settings_change_restarts_the_pods() -> None:
    def checksum(*sets: str) -> str:
        return pod_template(render("stage", *sets))["metadata"]["annotations"][
            "checksum/config"
        ]

    # A new ConfigMap changes the pod template, so the pods roll out; a
    # change elsewhere leaves the hash as it was.
    assert checksum("config.maxReactions=768") != checksum()
    assert checksum("replicas=2") == checksum()


def test_helm_test_pod_checks_the_environment_limit() -> None:
    pod = render("production")["Pod", "hte-lab-test-health"]
    assert pod["metadata"]["annotations"]["helm.sh/hook"] == "test"
    (container,) = pod["spec"]["containers"]
    assert container["image"] == "hte-lab-serve:0.12.0"
    assert '["max_reactions"] == 96' in container["command"][-1]


@pytest.mark.parametrize(
    "assignment",
    [
        "config.maxReactions=0",
        "service.nodePort=80",
        "model.version=latest",
        "image.pullPolicy=Sometimes",
        "replicas=0",
    ],
)
def test_schema_refuses_bad_values_before_the_cluster(assignment: str) -> None:
    result = helm(
        "template",
        "hte-lab",
        str(CHART),
        "-f",
        str(CHART / "values-stage.yaml"),
        "--set",
        assignment,
    )
    assert result.returncode != 0
    assert "schema" in result.stderr.lower(), result.stderr
