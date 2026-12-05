"""Download plates of the original HTE screen as they would arrive from the lab.

The screen was run on three 1536-well plates. Each plate is saved to its own
file, data/plates/plate<N>.csv, unchanged apart from the row filter, so adding
a plate later adds one file and leaves the others byte-for-byte the same.

The table comes from the doylelab/rxnpredict repository (Ahneman et al.,
Science 2018), pinned to one commit so the result is always the same.

Usage:
    uv run python scripts/fetch_plates.py --plates 1
    uv run python scripts/fetch_plates.py --plates 1 2 3
"""

import argparse
import csv
import io
import urllib.request
from pathlib import Path

COMMIT = "57e15fdb7f7483c6bf3a601df69f6ac9e5af6965"
URL = f"https://raw.githubusercontent.com/doylelab/rxnpredict/{COMMIT}/data_table.csv"
OUTPUT_DIR = Path("data/plates")


def download_text(url: str) -> str:
    with urllib.request.urlopen(url, timeout=60) as response:
        return response.read().decode("utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download plates of the screen.")
    parser.add_argument(
        "--plates", type=int, nargs="+", choices=[1, 2, 3], required=True
    )
    parser.add_argument("--url", default=URL)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()

    reader = csv.DictReader(io.StringIO(download_text(args.url)))
    if reader.fieldnames is None:
        raise ValueError("the downloaded table is empty")
    fieldnames = list(reader.fieldnames)
    rows = list(reader)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for plate in args.plates:
        plate_rows = [row for row in rows if row["plate"] == str(plate)]
        if not plate_rows:
            raise ValueError(f"plate {plate} not found in the table")
        path = args.output_dir / f"plate{plate}.csv"
        with open(path, "w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fieldnames, lineterminator="\n")
            writer.writeheader()
            writer.writerows(plate_rows)
        print(f"Plate {plate}: {len(plate_rows)} wells -> {path}")


if __name__ == "__main__":
    main()
