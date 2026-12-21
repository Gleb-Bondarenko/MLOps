"""Intake of new plates from the lab robot, every ten minutes.

    wait_for_plates >> extract >> transform >> load >> report

wait_for_plates (FileSensor) waits for plate<N>.csv files in the lab's
incoming folder. When one appears, extract claims the files, transform checks
every well against the reagent catalog, load adds the accepted reactions to
the lab's table and report archives the files with a summary. Without a new
plate the sensor gives up after nine minutes and the run ends as skipped, not
failed: no plate is a normal state, not an error.

The tasks pass each other small values through XCom: the batch name, file
paths and counts, never the tables. The work itself is in hte_lab.intake;
this file only schedules and orders it.
"""

import os
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from airflow.providers.standard.sensors.filesystem import FileSensor
from airflow.sdk import dag, get_current_context, task

from hte_lab import intake

LAB = Path(os.environ.get("HTE_LAB_LAB_DIR", "/opt/airflow/lab"))


@dag(
    dag_id="plate_intake",
    description="Check new HTE plates and add their reactions to the lab table",
    schedule=timedelta(minutes=10),
    start_date=datetime(2026, 12, 1),
    # Only runs from now on: no catching up on every ten minutes since December 1.
    catchup=False,
    # One run at a time: two runs must not claim the same files.
    max_active_runs=1,
    # A failed task is tried again twice, 30 s apart: a file still being
    # copied or a busy disk usually clears by then.
    default_args={"retries": 2, "retry_delay": timedelta(seconds=30)},
    tags=["hte-lab"],
)
def plate_intake() -> None:
    wait_for_plates = FileSensor(
        task_id="wait_for_plates",
        # The connection fs_default points at "/" (AIRFLOW_CONN_FS_DEFAULT in
        # airflow/compose.yaml), so the path below is used as it is.
        fs_conn_id="fs_default",
        filepath=str(LAB / "incoming" / intake.PLATE_PATTERN),
        poke_interval=30,
        timeout=9 * 60,
        # Between checks the sensor frees its worker slot instead of
        # sleeping in it.
        mode="reschedule",
        # Timing out marks the run skipped, not failed.
        soft_fail=True,
    )

    # multiple_outputs=False: each task returns one dict as one XCom. Without
    # it Airflow, seeing "-> dict", would also push every key on its own.
    @task(multiple_outputs=False)
    def extract() -> dict[str, Any]:
        batch = intake.batch_name(get_current_context()["run_id"])
        files = intake.claim(LAB, batch)
        return {"batch": batch, "files": [str(path) for path in files]}

    @task(multiple_outputs=False)
    def transform(claimed: dict[str, Any]) -> dict[str, Any]:
        files = [Path(name) for name in claimed["files"]]
        work = LAB / "work" / claimed["batch"]
        return {"batch": claimed["batch"], **intake.transform(files, work)}

    @task(multiple_outputs=False)
    def load(checked: dict[str, Any]) -> dict[str, Any]:
        loaded = intake.load(Path(checked["clean"]), LAB / "reactions.csv")
        return {**checked, **loaded}

    @task
    def report(summary: dict[str, Any]) -> str:
        batch = summary.pop("batch")
        path = intake.finish(LAB, batch, summary)
        print(
            f"{batch}: {summary['accepted']} accepted, "
            f"{summary['rejected']} rejected, {summary['added']} new; {path}"
        )
        return str(path)

    claimed = extract()
    wait_for_plates >> claimed
    report(load(transform(claimed)))


plate_intake_dag = plate_intake()
