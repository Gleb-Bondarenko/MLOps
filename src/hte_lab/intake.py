"""Intake of new plates from the lab: the steps of the Airflow DAG plate_intake.

The robot drops plate files into ``incoming/``. A run claims them, checks
every well against the reagent catalog, adds the accepted reactions to the
lab's table and archives the files with a report. Airflow only schedules,
orders and retries these steps; the logic lives here, so it is tested
without Airflow and behaves the same in the container and in a test.

Only the standard library and the project's catalog are used, so the
Airflow image runs this module without installing anything.

Layout of the lab folder::

    incoming/             new plate<N>.csv files
    work/<batch>/         files claimed by a run, with clean.csv and rejected.csv
    archive/<batch>/      the same folder once the run is done
    reports/<batch>.json  what the run did
    reactions.csv         every accepted reaction, one row per reaction
"""

import csv
import json
import math
import os
import re
import shutil
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from hte_lab.reagents import ROLES, ReagentCatalog
from hte_lab.space import Conditions, ReactionSpace

PLATE_PATTERN = "plate*.csv"
REQUIRED = ("plate", *ROLES, "yield")
CLEAN_COLUMNS = ["reaction_index", "plate", *ROLES, "yield"]
REJECTED_COLUMNS = ["file", "line", "reason", *REQUIRED]
# How empty wells are written: blank, or NA/NaN as pandas and R write them.
MISSING = {"", "na", "nan", "none", "null"}


@dataclass
class PlateCheck:
    """What the check of one plate file found: accepted reactions come with
    the line of the file they were read from."""

    wells: int = 0
    controls: int = 0
    accepted: list[tuple[int, dict[str, Any]]] = field(default_factory=list)
    rejected: list[dict[str, Any]] = field(default_factory=list)


def batch_name(run_id: str) -> str:
    """A folder name for one run.

    Airflow run ids hold ':' and '+', which Windows does not allow in file
    names, and the lab folder is mounted from a Windows disk.
    """
    return re.sub(r"[^A-Za-z0-9._-]+", "_", run_id).strip("_")


def claim(lab: Path, batch: str) -> list[Path]:
    """Move new plate files from incoming/ into the run's work folder.

    A file moved here belongs to this run and no other run picks it up. A
    retry finds the files it moved before, so claiming twice is harmless.

    Raises:
        FileExistsError: If a new file has the name of one already claimed.
    """
    work = lab / "work" / batch
    work.mkdir(parents=True, exist_ok=True)
    for path in sorted((lab / "incoming").glob(PLATE_PATTERN)):
        target = work / path.name
        if target.exists():
            raise FileExistsError(f"{path.name} is already in {work}")
        path.replace(target)
    return sorted(work.glob(PLATE_PATTERN))


def check_plate(
    path: Path, catalog: ReagentCatalog, space: ReactionSpace
) -> PlateCheck:
    """Sort the wells of one plate file into accepted, rejected and controls.

    Control wells, without a reagent of some role or without a yield, are
    counted and dropped, as in the pipeline's prepare stage. A well is
    rejected, with the reason, when its plate number or yield is not a
    number, its yield is outside 0-100% or a reagent is not in the catalog.
    Accepted wells get the catalog spelling of every name and their index
    in the reaction space.
    """
    check = PlateCheck()
    with open(path, encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        missing = [name for name in REQUIRED if name not in (reader.fieldnames or [])]
        if missing:
            reason = f"missing columns: {', '.join(missing)}"
            check.rejected.append(_rejected(path, 1, reason, {}))
            return check
        for line, row in enumerate(reader, start=2):
            check.wells += 1
            values = {name: (row[name] or "").strip() for name in REQUIRED}
            if any(values[name].casefold() in MISSING for name in (*ROLES, "yield")):
                check.controls += 1
                continue
            try:
                check.accepted.append((line, _reaction(values, catalog, space)))
            except (KeyError, ValueError) as error:
                reason = error.args[0]
                check.rejected.append(_rejected(path, line, reason, values))
    return check


def _reaction(
    values: dict[str, str], catalog: ReagentCatalog, space: ReactionSpace
) -> dict[str, Any]:
    try:
        plate = int(values["plate"])
    except ValueError:
        raise ValueError(f"plate is not a whole number: {values['plate']!r}") from None
    try:
        yield_ = float(values["yield"])
    except ValueError:
        raise ValueError(f"yield is not a number: {values['yield']!r}") from None
    if not math.isfinite(yield_) or not 0 <= yield_ <= 100:
        raise ValueError(f"yield outside 0-100%: {values['yield']}")
    names = {role: catalog.get(role, values[role]).name for role in ROLES}
    return {
        "reaction_index": space.index(Conditions(**names)),
        "plate": plate,
        **names,
        "yield": yield_,
    }


def _rejected(
    path: Path, line: int, reason: str, values: dict[str, Any]
) -> dict[str, Any]:
    return {"file": path.name, "line": line, "reason": reason, **values}


def transform(
    files: Iterable[Path], out_dir: Path, catalog: ReagentCatalog | None = None
) -> dict[str, Any]:
    """Check every claimed file and write clean.csv and rejected.csv.

    A reaction that appears twice in one batch is kept once: the second well
    is rejected and points at the first. Returns a summary that fits in an
    XCom: counts and the paths of the two tables, not the tables themselves.
    """
    catalog = catalog or ReagentCatalog.default()
    space = ReactionSpace(catalog)
    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    first_seen: dict[int, str] = {}  # reaction index -> "file, line N"
    per_file: dict[str, dict[str, int]] = {}

    for path in files:
        check = check_plate(path, catalog, space)
        kept = 0
        for line, reaction in check.accepted:
            index = reaction["reaction_index"]
            if index in first_seen:
                reason = f"repeats reaction {index} of {first_seen[index]}"
                check.rejected.append(_rejected(path, line, reason, reaction))
                continue
            first_seen[index] = f"{path.name}, line {line}"
            accepted.append(reaction)
            kept += 1
        rejected.extend(check.rejected)
        per_file[path.name] = {
            "wells": check.wells,
            "accepted": kept,
            "controls": check.controls,
            "rejected": len(check.rejected),
        }

    accepted.sort(key=lambda reaction: reaction["reaction_index"])
    out_dir.mkdir(parents=True, exist_ok=True)
    clean_path = out_dir / "clean.csv"
    rejected_path = out_dir / "rejected.csv"
    _write_csv(clean_path, CLEAN_COLUMNS, accepted)
    _write_csv(rejected_path, REJECTED_COLUMNS, rejected)
    return {
        "files": per_file,
        "accepted": len(accepted),
        "rejected": len(rejected),
        "controls": sum(counts["controls"] for counts in per_file.values()),
        "clean": str(clean_path),
        "rejected_table": str(rejected_path),
    }


def load(clean_path: Path, store: Path) -> dict[str, int]:
    """Add the batch's reactions to the lab's table of measured reactions.

    A reaction already in the table keeps its first measurement, so loading
    the same batch again adds nothing. The table is written to a temporary
    file and then renamed over the old one: a crash in the middle never
    leaves a half-written table.
    """
    table: dict[int, dict[str, str]] = {}
    if store.exists():
        table = {int(row["reaction_index"]): row for row in _read_csv(store)}
    batch = _read_csv(clean_path)
    added = 0
    for row in batch:
        index = int(row["reaction_index"])
        if index not in table:
            table[index] = row
            added += 1
    rows = [table[index] for index in sorted(table)]
    store.parent.mkdir(parents=True, exist_ok=True)
    temporary = store.with_name(store.name + ".tmp")
    _write_csv(temporary, CLEAN_COLUMNS, rows)
    os.replace(temporary, store)
    return {"added": added, "already_loaded": len(batch) - added, "total": len(rows)}


def finish(lab: Path, batch: str, summary: dict[str, Any]) -> Path:
    """Move the run's work folder to archive/ and write the run's report.

    Returns the path of the report. Running it again after a retry finds
    the folder already archived and only rewrites the report.
    """
    work = lab / "work" / batch
    archive = lab / "archive" / batch
    if work.exists():
        archive.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(work, archive)
    # The tables moved with the folder: the report points at the archive.
    counts = {
        key: value
        for key, value in summary.items()
        if key not in ("clean", "rejected_table")
    }
    report = lab / "reports" / f"{batch}.json"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(
        json.dumps({"batch": batch, "archive": str(archive), **counts}, indent=2)
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return report


def _read_csv(path: Path) -> list[dict[str, str]]:
    with open(path, encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def _write_csv(path: Path, columns: list[str], rows: Iterable[dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(
            {column: row.get(column, "") for column in columns} for row in rows
        )
