"""Checks of the Airflow DAG plate_intake and of the setup that runs it.

The DAG checks need Airflow, which is not a project dependency: it runs in
its own image. Without Airflow they are skipped, unless
HTE_LAB_REQUIRE_AIRFLOW is set, as in the CI job that installs it.
"""

import importlib.util
import os
import re
from pathlib import Path
from types import ModuleType

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
DAG_FILE = ROOT / "airflow" / "dags" / "plate_intake.py"

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def dag_module() -> ModuleType:
    if not os.environ.get("HTE_LAB_REQUIRE_AIRFLOW"):
        # airflow.sdk, not airflow: the repository's own airflow/ folder can
        # pass for a package named airflow when Airflow is not installed.
        pytest.importorskip("airflow.sdk")
    spec = importlib.util.spec_from_file_location("plate_intake", DAG_FILE)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_compose_runs_the_airflow_version_checked_in_ci() -> None:
    compose = yaml.safe_load(
        (ROOT / "airflow" / "compose.yaml").read_text(encoding="utf-8")
    )
    workflow = yaml.safe_load(
        (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    )
    image = compose["services"]["airflow"]["image"]
    assert image == f"apache/airflow:{workflow['env']['AIRFLOW_VERSION']}"


def test_lab_folder_stays_out_of_git() -> None:
    gitignore = (ROOT / ".gitignore").read_text(encoding="utf-8")
    assert re.search(r"^airflow/lab/$", gitignore, re.MULTILINE)


def test_tasks_run_in_order(dag_module: ModuleType) -> None:
    dag = dag_module.plate_intake_dag
    order = ["wait_for_plates", "extract", "transform", "load", "report"]
    assert set(dag.task_ids) == set(order)
    for upstream, downstream in zip(order, order[1:], strict=False):
        assert dag.get_task(downstream).upstream_task_ids == {upstream}


def test_one_run_at_a_time_and_no_catch_up(dag_module: ModuleType) -> None:
    dag = dag_module.plate_intake_dag
    assert dag.max_active_runs == 1
    assert dag.catchup is False


def test_sensor_waits_for_plates_without_holding_a_slot(
    dag_module: ModuleType,
) -> None:
    sensor = dag_module.plate_intake_dag.get_task("wait_for_plates")
    assert sensor.filepath.endswith("/incoming/plate*.csv")
    assert sensor.mode == "reschedule"
    assert sensor.soft_fail is True
    # The sensor gives up before the next scheduled run begins.
    assert sensor.timeout < 10 * 60


def test_every_task_is_retried(dag_module: ModuleType) -> None:
    for task in dag_module.plate_intake_dag.tasks:
        assert task.retries == 2, task.task_id
