"""Check the Kubernetes configuration of the service end to end, automatically.

    uv run python scripts/check_k8s.py

Repeats by script what HW11 showed by hand, in a namespace of its own that
is deleted at the end, so stage and production are not touched:

1. the settings come from the ConfigMap and the key from a Secret;
2. without the key /predict answers 401, with it 200; a batch above the
   limit gets 413;
3. a changed ConfigMap reaches the pods only after a restart;
4. a broken setting stalls the rollout, while the old pods keep serving,
   and ``rollout undo`` takes it back;
5. after every pod is recreated, the claim keeps its volume and the service
   still serves the same model;
6. the key appears neither in /health nor in the Deployment;
7. the LimitRange fills in resources a pod does not state;
8. the ResourceQuota stops a scale-up at its CPU limit.

Each check is printed as it runs; all of them are written to
reports/hw12_check.json. The exit code is 1 if any check failed.
Needs the kind cluster from HW10, the image hte-lab-serve:0.12.0 loaded into
its nodes and models/mlp.onnx (``dvc pull``).
"""

import argparse
import base64
import hashlib
import json
import os
import re
import secrets
import subprocess
import time
import uuid
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
K8S = ROOT / "k8s"
MODEL = ROOT / "models" / "mlp.onnx"
DEPLOYMENT = "deployment/hte-lab-serve"
APP = "app=hte-lab-serve"
REACTION = {
    "aryl_halide": "1-iodo-4-methoxybenzene",
    "ligand": "AdBrettPhos",
    "base": "MTBD",
    "additive": "5-phenylisoxazole",
}


@dataclass
class Check:
    name: str
    passed: bool
    detail: str


class Checks:
    """Collects the results and prints each one as it comes."""

    def __init__(self) -> None:
        self.results: list[Check] = []

    def add(self, name: str, passed: bool, detail: str) -> bool:
        self.results.append(Check(name, passed, detail))
        print(f"{'PASS' if passed else 'FAIL'}  {name}: {detail}", flush=True)
        return passed

    @property
    def passed(self) -> bool:
        return all(check.passed for check in self.results)


def kubectl(
    *args: str, stdin: str | None = None, check: bool = True
) -> subprocess.CompletedProcess[str]:
    """Run kubectl with a list of arguments: no shell, so no quoting trouble."""
    result = subprocess.run(
        ["kubectl", *args],
        input=stdin,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if check and result.returncode != 0:
        raise RuntimeError(f"kubectl {' '.join(args)}\n{result.stderr.strip()}")
    return result


def jsonpath(ns: str, kind: str, path: str) -> str:
    return kubectl("-n", ns, "get", kind, "-o", f"jsonpath={path}").stdout.strip()


def rollout(ns: str, timeout: str = "180s") -> bool:
    status = kubectl(
        "-n", ns, "rollout", "status", DEPLOYMENT, f"--timeout={timeout}", check=False
    )
    return status.returncode == 0


def wait_ready(ns: str, replicas: int = 3, timeout: float = 180) -> bool:
    """Poll until the Deployment reports this many ready replicas.

    Right after pods are deleted, rollout status can still read the old,
    all-ready status; the count of ready replicas cannot.
    """
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        ready = jsonpath(ns, "deployment/hte-lab-serve", "{.status.readyReplicas}")
        if ready == str(replicas):
            return True
        time.sleep(3)
    return False


def set_limit(ns: str, value: str) -> None:
    patch = json.dumps({"data": {"HTE_LAB_MAX_REACTIONS": value}})
    kubectl(
        "-n", ns, "patch", "configmap", "hte-lab-config", "--type=merge", "-p", patch
    )


@contextmanager
def forwarded(ns: str) -> Generator[httpx.Client]:
    """An HTTP client for one pod of the Deployment, via kubectl port-forward.

    The namespace gets no NodePort Service: node ports are shared by the whole
    cluster, and 30080 belongs to stage. ":8000" lets kubectl pick a free
    local port, which it prints in its first line.
    """
    process = subprocess.Popen(
        ["kubectl", "-n", ns, "port-forward", DEPLOYMENT, ":8000"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    try:
        assert process.stdout is not None
        line = process.stdout.readline()
        found = re.search(r"127\.0\.0\.1:(\d+)", line)
        if not found:
            raise RuntimeError(f"port-forward did not start: {line!r}")
        url = f"http://127.0.0.1:{found.group(1)}"
        with httpx.Client(base_url=url, timeout=10.0, trust_env=False) as client:
            yield client
    finally:
        process.terminate()
        process.wait(timeout=10)


def predict(client: httpx.Client, n: int = 1, key: str | None = None) -> int:
    headers = {"X-API-Key": key} if key else {}
    answer = client.post(
        "/predict", json={"reactions": [REACTION] * n}, headers=headers
    )
    return answer.status_code


def set_up(ns: str, key: str) -> None:
    """The namespace, its settings, its key and a claim holding model v1."""
    kubectl("create", "namespace", ns)
    kubectl("label", "namespace", ns, "app.kubernetes.io/part-of=hte-lab")
    kubectl("-n", ns, "apply", "-f", str(K8S / "config" / "stage.yaml"))
    kubectl("-n", ns, "apply", "-f", str(K8S / "quota.yaml"))
    # The key goes in through stdin, not the command line, where other
    # processes could see it.
    secret = {
        "apiVersion": "v1",
        "kind": "Secret",
        "metadata": {"name": "hte-lab-api"},
        "data": {"api-key": base64.b64encode(key.encode()).decode()},
    }
    kubectl("-n", ns, "apply", "-f", "-", stdin=json.dumps(secret))
    kubectl("-n", ns, "apply", "-f", str(K8S / "storage" / "models-pvc.yaml"))
    kubectl("-n", ns, "apply", "-f", str(K8S / "storage" / "models-loader.yaml"))
    kubectl(
        "-n",
        ns,
        "wait",
        "--for=condition=Ready",
        "pod/hte-lab-models-loader",
        "--timeout=120s",
    )
    loader = "hte-lab-models-loader"
    kubectl("-n", ns, "exec", loader, "--", "mkdir", "-p", "/models/v1")
    # kubectl cp reads "C:" in a Windows path as a pod name, so the model goes
    # by a relative path with forward slashes.
    source = os.path.relpath(MODEL).replace("\\", "/")
    kubectl("cp", source, f"{ns}/{loader}:/models/v1/mlp.onnx")
    kubectl("-n", ns, "delete", "pod", loader, "--wait=true")
    kubectl("-n", ns, "apply", "-f", str(K8S / "deployment.yaml"))


def run_checks(ns: str, key: str, checks: Checks) -> None:
    sha = hashlib.sha256(MODEL.read_bytes()).hexdigest()[:12]

    # 1-2. Settings, key and limit as deployed.
    checks.add("rollout", rollout(ns), "three replicas ready")
    with forwarded(ns) as client:
        health = client.get("/health").json()
        checks.add(
            "settings from ConfigMap and Secret",
            health.get("max_reactions") == 1536 and health.get("api_key_required"),
            f"max_reactions={health.get('max_reactions')}, "
            f"api_key_required={health.get('api_key_required')}",
        )
        checks.add(
            "model from the claim",
            health.get("model_sha256") == sha,
            f"served {health.get('model_sha256')}, file {sha}",
        )
        codes = (
            predict(client),
            predict(client, key="wrong"),
            predict(client, key=key),
        )
        checks.add("API key", codes == (401, 401, 200), f"none/wrong/right -> {codes}")
        over = predict(client, n=1537, key=key)
        checks.add("batch limit", over == 413, f"1537 reactions -> {over}")

        # 3. A changed ConfigMap is not seen until the pods restart.
        set_limit(ns, "2")
        time.sleep(5)
        still = client.get("/health").json().get("max_reactions")
        checks.add("ConfigMap read at start", still == 1536, f"before restart: {still}")
    kubectl("-n", ns, "rollout", "restart", DEPLOYMENT)
    checks.add("restart", rollout(ns), "rolled out with the new setting")
    with forwarded(ns) as client:
        limit = client.get("/health").json().get("max_reactions")
        over = predict(client, n=3, key=key)
        checks.add(
            "ConfigMap after restart",
            limit == 2 and over == 413,
            f"max_reactions={limit}, 3 reactions -> {over}",
        )

    # 4. A broken setting: the new replica never becomes ready.
    set_limit(ns, "many")
    kubectl("-n", ns, "rollout", "restart", DEPLOYMENT)
    stalled = not rollout(ns, timeout="45s")
    ready = jsonpath(ns, "deployment/hte-lab-serve", "{.status.readyReplicas}")
    checks.add(
        "broken setting stalls the rollout",
        stalled and ready == "3",
        f"rollout finished: {not stalled}, ready replicas: {ready}",
    )
    set_limit(ns, "2")
    kubectl("-n", ns, "rollout", "undo", DEPLOYMENT)
    checks.add("rollout undo", rollout(ns), "back to the last working revision")

    # 5. The data outlives every pod.
    volume = jsonpath(ns, "pvc/hte-lab-models", "{.spec.volumeName}")
    kubectl("-n", ns, "delete", "pod", "-l", APP, "--wait=true")
    checks.add("pods recreated", wait_ready(ns), "the ReplicaSet replaced all three")
    after = jsonpath(ns, "pvc/hte-lab-models", "{.spec.volumeName}")
    phase = jsonpath(ns, "pvc/hte-lab-models", "{.status.phase}")
    with forwarded(ns) as client:
        served = client.get("/health").json().get("model_sha256")
        text = client.get("/health").text
    checks.add(
        "volume outlives the pods",
        after == volume and phase == "Bound" and served == sha,
        f"{phase}, same volume: {after == volume}, model {served}",
    )

    # 6. The key stays in the Secret.
    spec = kubectl("-n", ns, "get", DEPLOYMENT, "-o", "json").stdout
    checks.add(
        "key not exposed",
        key not in text and key not in spec,
        "absent from /health and from the Deployment",
    )

    # 7. LimitRange defaults, seen in a server-side dry run: nothing is created.
    pod = kubectl(
        "-n",
        ns,
        "run",
        "defaults-check",
        "--image=hte-lab-serve:0.12.0",
        "--restart=Never",
        "--dry-run=server",
        "-o",
        "json",
        "--",
        "sleep",
        "1",
    ).stdout
    resources = json.loads(pod)["spec"]["containers"][0]["resources"]
    checks.add(
        "LimitRange defaults",
        resources.get("limits") == {"cpu": "200m", "memory": "128Mi"},
        json.dumps(resources),
    )

    # 8. The quota caps a scale-up: 6 replicas x 0.5 CPU = the 3 CPU limit.
    kubectl("-n", ns, "scale", DEPLOYMENT, "--replicas=20")
    time.sleep(20)
    created = jsonpath(ns, "deployment/hte-lab-serve", "{.status.replicas}")
    events = kubectl(
        "-n",
        ns,
        "get",
        "events",
        "--field-selector",
        "reason=FailedCreate",
        "-o",
        "jsonpath={.items[*].message}",
    ).stdout
    checks.add(
        "quota caps the scale-up",
        created == "6" and "exceeded quota" in events,
        f"20 requested, {created} created; refusal: {'exceeded quota' in events}",
    )
    kubectl("-n", ns, "scale", DEPLOYMENT, "--replicas=3")


def main() -> None:
    parser = argparse.ArgumentParser(description="Check the Kubernetes configuration.")
    parser.add_argument("--keep", action="store_true", help="keep the namespace")
    parser.add_argument(
        "--report", type=Path, default=ROOT / "reports" / "hw12_check.json"
    )
    args = parser.parse_args()

    ns = f"hte-lab-check-{uuid.uuid4().hex[:6]}"
    key = secrets.token_urlsafe(24)
    checks = Checks()
    started = time.monotonic()
    print(f"namespace {ns}", flush=True)
    try:
        set_up(ns, key)
        run_checks(ns, key, checks)
    except Exception as error:  # a failed step is a failed check, then clean up
        checks.add("script", False, str(error))
    finally:
        if not args.keep:
            kubectl("delete", "namespace", ns, "--wait=true", check=False)
            print(f"namespace {ns} deleted", flush=True)

    report = {
        "checked_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "namespace": ns,
        "seconds": round(time.monotonic() - started),
        "passed": checks.passed,
        "checks": [asdict(check) for check in checks.results],
    }
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    passed = sum(check.passed for check in checks.results)
    print(f"\n{passed} of {len(checks.results)} checks passed -> {args.report.name}")
    raise SystemExit(0 if checks.passed else 1)


if __name__ == "__main__":
    main()
