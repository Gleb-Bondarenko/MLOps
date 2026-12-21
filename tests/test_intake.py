"""Checks of the plate intake that the Airflow DAG runs, without Airflow."""

import csv
import json
from pathlib import Path

import pandas as pd
import pytest

from hte_lab import intake
from hte_lab.reagents import ROLES, ReagentCatalog
from hte_lab.space import ReactionSpace

pytestmark = pytest.mark.unit


def make_plate(plate: int, offset: int, n_reactions: int) -> pd.DataFrame:
    """``n_reactions`` complete reactions, every 7th of the space from
    ``offset``, plus one control well without an additive."""
    space = ReactionSpace(ReagentCatalog.default())
    rows = [
        {"plate": plate, **vars(space[index]), "yield": 10.0 + index % 80}
        for index in range(offset, len(space), 7)[:n_reactions]
    ]
    control = {**rows[0], "additive": None, "yield": 0.0}
    return pd.DataFrame([*rows, control], columns=["plate", *ROLES, "yield"])


def write_plate(path: Path, table: pd.DataFrame) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False, lineterminator="\n")
    return path


def read(path: Path) -> list[dict[str, str]]:
    with open(path, encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


@pytest.fixture
def lab(tmp_path: Path) -> Path:
    return tmp_path / "lab"


@pytest.fixture
def plate() -> pd.DataFrame:
    """Ten complete reactions and one control well."""
    return make_plate(1, 0, 10)


def test_batch_name_is_a_valid_windows_folder_name() -> None:
    name = intake.batch_name("scheduled__2026-12-20T12:00:00+00:00")
    assert name == "scheduled__2026-12-20T12_00_00_00_00"
    assert not set(name) & set(':+<>"/\\|?*')


def test_claim_moves_only_plate_files_and_survives_a_retry(
    lab: Path, plate: pd.DataFrame
) -> None:
    write_plate(lab / "incoming" / "plate1.csv", plate)
    write_plate(lab / "incoming" / "plate2.csv", plate)
    # A file still being written and a stray file stay where they are.
    (lab / "incoming" / ".plate3.csv.part").write_text("plate\n", encoding="utf-8")
    (lab / "incoming" / "notes.txt").write_text("hello\n", encoding="utf-8")

    first = intake.claim(lab, "b1")
    again = intake.claim(lab, "b1")

    assert [path.name for path in first] == ["plate1.csv", "plate2.csv"]
    assert again == first
    assert sorted(p.name for p in (lab / "incoming").iterdir()) == [
        ".plate3.csv.part",
        "notes.txt",
    ]


def test_claim_refuses_to_overwrite_a_claimed_file(
    lab: Path, plate: pd.DataFrame
) -> None:
    write_plate(lab / "incoming" / "plate1.csv", plate)
    intake.claim(lab, "b1")
    write_plate(lab / "incoming" / "plate1.csv", plate)
    with pytest.raises(FileExistsError):
        intake.claim(lab, "b1")


def test_good_wells_get_catalog_names_and_their_index(
    tmp_path: Path, plate: pd.DataFrame
) -> None:
    plate.loc[0, "ligand"] = "  xphos "
    path = write_plate(tmp_path / "plate1.csv", plate)
    catalog = ReagentCatalog.default()
    space = ReactionSpace(catalog)

    check = intake.check_plate(path, catalog, space)

    assert (check.wells, check.controls, len(check.rejected)) == (11, 1, 0)
    line, first = check.accepted[0]
    assert line == 2
    assert first["ligand"] == "XPhos"
    assert space[first["reaction_index"]].ligand == "XPhos"


@pytest.mark.parametrize(
    ("column", "value", "reason"),
    [
        ("ligand", "UnknownPhos", "unknown ligand: 'UnknownPhos'"),
        ("yield", "150", "yield outside 0-100%: 150"),
        ("yield", "-1", "yield outside 0-100%: -1"),
        ("yield", "inf", "yield outside 0-100%: inf"),
        ("yield", "high", "yield is not a number: 'high'"),
        ("plate", "one", "plate is not a whole number: 'one'"),
    ],
)
def test_bad_wells_are_rejected_with_the_reason(
    tmp_path: Path, plate: pd.DataFrame, column: str, value: str, reason: str
) -> None:
    plate[column] = plate[column].astype(object)
    plate.loc[3, column] = value
    path = write_plate(tmp_path / "plate1.csv", plate)
    catalog = ReagentCatalog.default()

    check = intake.check_plate(path, catalog, ReactionSpace(catalog))

    (rejected,) = check.rejected
    assert rejected["reason"] == reason
    assert (rejected["file"], rejected["line"]) == ("plate1.csv", 5)
    assert len(check.accepted) == 9


@pytest.mark.parametrize("empty", ["", "NA", "NaN", "null"])
def test_wells_without_a_reagent_or_yield_are_controls(
    tmp_path: Path, plate: pd.DataFrame, empty: str
) -> None:
    plate["base"] = plate["base"].astype(object)
    plate.loc[2, "base"] = empty
    path = write_plate(tmp_path / "plate1.csv", plate)
    catalog = ReagentCatalog.default()

    check = intake.check_plate(path, catalog, ReactionSpace(catalog))

    assert (check.controls, len(check.accepted), check.rejected) == (2, 9, [])


def test_a_file_without_the_needed_columns_is_rejected_whole(tmp_path: Path) -> None:
    path = tmp_path / "plate1.csv"
    path.write_text("plate,ligand,yield\n1,XPhos,50\n", encoding="utf-8")
    catalog = ReagentCatalog.default()

    check = intake.check_plate(path, catalog, ReactionSpace(catalog))

    (rejected,) = check.rejected
    assert rejected["reason"] == "missing columns: aryl_halide, base, additive"
    assert check.accepted == []


def test_transform_keeps_a_repeated_reaction_once(
    tmp_path: Path, plate: pd.DataFrame
) -> None:
    first = write_plate(tmp_path / "plate1.csv", plate)
    second = write_plate(tmp_path / "plate2.csv", plate.head(3))

    summary = intake.transform([first, second], tmp_path / "out")

    assert summary["files"] == {
        "plate1.csv": {"wells": 11, "accepted": 10, "controls": 1, "rejected": 0},
        "plate2.csv": {"wells": 3, "accepted": 0, "controls": 0, "rejected": 3},
    }
    assert (summary["accepted"], summary["rejected"], summary["controls"]) == (10, 3, 1)
    clean = read(Path(summary["clean"]))
    indices = [int(row["reaction_index"]) for row in clean]
    assert indices == sorted(indices)
    rejected = read(Path(summary["rejected_table"]))
    assert rejected[0]["reason"].endswith("of plate1.csv, line 2")
    json.dumps(summary)  # an XCom must be JSON


def test_load_adds_new_reactions_and_is_idempotent(
    tmp_path: Path, plate: pd.DataFrame
) -> None:
    out = tmp_path / "out"
    store = tmp_path / "lab" / "reactions.csv"
    first = intake.transform([write_plate(tmp_path / "plate1.csv", plate)], out)

    assert intake.load(Path(first["clean"]), store) == {
        "added": 10,
        "already_loaded": 0,
        "total": 10,
    }
    assert intake.load(Path(first["clean"]), store) == {
        "added": 0,
        "already_loaded": 10,
        "total": 10,
    }

    other = make_plate(2, 5, 4).dropna()
    second = intake.transform([write_plate(tmp_path / "plate2.csv", other)], out)
    assert intake.load(Path(second["clean"]), store)["total"] == 14
    assert not store.with_name("reactions.csv.tmp").exists()


def test_a_whole_run_from_incoming_to_archive(lab: Path, plate: pd.DataFrame) -> None:
    write_plate(lab / "incoming" / "plate1.csv", plate)
    batch = intake.batch_name("manual__2026-12-20T12:00:00+00:00")

    files = intake.claim(lab, batch)
    checked = intake.transform(files, lab / "work" / batch)
    loaded = intake.load(Path(checked["clean"]), lab / "reactions.csv")
    report = intake.finish(lab, batch, {**checked, **loaded})
    again = intake.finish(lab, batch, {**checked, **loaded})  # a retry

    assert again == report
    summary = json.loads(report.read_text(encoding="utf-8"))
    assert (summary["accepted"], summary["added"], summary["total"]) == (10, 10, 10)
    assert "clean" not in summary
    archive = lab / "archive" / batch
    assert summary["archive"] == str(archive)
    assert sorted(p.name for p in archive.iterdir()) == [
        "clean.csv",
        "plate1.csv",
        "rejected.csv",
    ]
    assert not (lab / "work" / batch).exists()
    assert list((lab / "incoming").iterdir()) == []
