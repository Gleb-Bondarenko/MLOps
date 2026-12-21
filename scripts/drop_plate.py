"""Drop plate files into the lab's incoming folder, as the robot would.

Each file is written under a temporary name and then renamed, so the
FileSensor, which looks for plate*.csv, never sees a half-written file.
--spoil adds three bad wells to show how the intake rejects them: an
unknown ligand, a yield of 150% and a reaction repeated on the plate.

Usage:
    uv run python scripts/drop_plate.py 1
    uv run python scripts/drop_plate.py 2 --spoil
"""

import argparse
import csv
import os
from pathlib import Path

from hte_lab.intake import MISSING

PLATES_DIR = Path("data/plates")
INCOMING_DIR = Path("airflow/lab/incoming")
COLUMNS = ("aryl_halide", "ligand", "base", "additive", "yield")


def spoil(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    complete = [
        row
        for row in rows
        if all(row[name].strip().casefold() not in MISSING for name in COLUMNS)
    ]
    unknown = {**complete[0], "ligand": "UnknownPhos"}
    too_high = {**complete[1], "yield": "150"}
    repeated = dict(complete[2])
    return [*rows, unknown, too_high, repeated]


def main() -> None:
    parser = argparse.ArgumentParser(description="Drop plates into incoming/.")
    parser.add_argument("plates", type=int, nargs="+")
    parser.add_argument("--spoil", action="store_true", help="add three bad wells")
    parser.add_argument("--incoming", type=Path, default=INCOMING_DIR)
    args = parser.parse_args()

    args.incoming.mkdir(parents=True, exist_ok=True)
    for plate in args.plates:
        source = PLATES_DIR / f"plate{plate}.csv"
        with open(source, encoding="utf-8", newline="") as file:
            reader = csv.DictReader(file)
            fieldnames = list(reader.fieldnames or [])
            rows = list(reader)
        if args.spoil:
            rows = spoil(rows)
        target = args.incoming / source.name
        partial = args.incoming / f".{source.name}.part"
        with open(partial, "w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fieldnames, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        os.replace(partial, target)
        print(f"{source} -> {target}: {len(rows)} wells")


if __name__ == "__main__":
    main()
