"""Build the reagent catalog from the original screen's published reagent lists.

The lists come from the doylelab/rxnpredict repository (Ahneman et al.,
Science 2018), pinned to one commit so the result is always the same.

Usage:
    uv run python scripts/fetch_reagents.py
"""

import argparse
import csv
import io
import urllib.request
from pathlib import Path

COMMIT = "57e15fdb7f7483c6bf3a601df69f6ac9e5af6965"
BASE_URL = f"https://raw.githubusercontent.com/doylelab/rxnpredict/{COMMIT}/smiles"
OUTPUT = Path("src/hte_lab/resources/reagents.csv")

# role -> (file in the source repository, SMILES column, expected count)
SOURCES = {
    "aryl_halide": ("aryl_halide-list.csv", "Aryl_halide_SMILES", 15),
    "ligand": ("ligand-list.csv", "Ligand_SMILES", 4),
    "base": ("base-list.csv", "Base_SMILES", 3),
    "additive": ("additive-list.csv", "Additive_SMILES", 23),
}


def download_text(url: str) -> str:
    with urllib.request.urlopen(url, timeout=30) as response:
        return response.read().decode("utf-8")


def build_rows(base_url: str) -> list[tuple[str, str, str]]:
    rows: list[tuple[str, str, str]] = []
    for role, (filename, smiles_column, expected) in SOURCES.items():
        text = download_text(f"{base_url}/{filename}")
        records = list(csv.DictReader(io.StringIO(text)))
        if len(records) != expected:
            raise ValueError(
                f"{filename}: expected {expected} rows, got {len(records)}"
            )
        for record in records:
            rows.append((role, record["name"].strip(), record[smiles_column].strip()))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the reagent catalog.")
    parser.add_argument("--base-url", default=BASE_URL)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()

    rows = build_rows(args.base_url)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["role", "name", "smiles"])
        writer.writerows(rows)
    print(f"Wrote {len(rows)} reagents to {args.output}")


if __name__ == "__main__":
    main()
