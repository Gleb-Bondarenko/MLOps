"""Stage 1: turn raw plate files into clean train and test tables.

Raw plates hold every well of the screen, including control wells without an
aryl halide or an additive. This stage keeps complete reactions only, replaces
reagent names with their catalog spelling, gives every reaction its index in
the reaction space and splits the reactions into train and test sets.
"""

import json
from pathlib import Path

import pandas as pd

from hte_lab.pipeline.config import (
    PLATES_DIR,
    PREPARED_DIR,
    SUMMARY_PATH,
    TEST_PATH,
    TRAIN_PATH,
    load_params,
    read_table,
)

from hte_lab.reagents import ROLES, ReagentCatalog
from hte_lab.space import Conditions, ReactionSpace

COLUMNS = ["reaction_index", "plate", *ROLES, "yield"]


def load_plates(plates_dir: Path) -> pd.DataFrame:
    """Read every plate<N>.csv file in a directory into one table."""
    files = sorted(plates_dir.glob("plate*.csv"))
    if not files:
        raise FileNotFoundError(f"no plate files in {plates_dir}")
    return pd.concat([read_table(file) for file in files], ignore_index=True)


def clean_reactions(raw: pd.DataFrame, catalog: ReagentCatalog) -> pd.DataFrame:
    """Keep complete reactions with catalog names and reaction indices.

    Raises:
        KeyError: If a reagent is not in the catalog.
        ValueError: If a yield is outside 0-100% or a reaction is repeated.
    """
    complete = raw.dropna(subset=[*ROLES, "yield"])
    space = ReactionSpace(catalog)

    records = []
    for row in complete.to_dict("records"):
        conditions = Conditions(
            aryl_halide=catalog.get("aryl_halide", row["aryl_halide"]).name,
            ligand=catalog.get("ligand", row["ligand"]).name,
            base=catalog.get("base", row["base"]).name,
            additive=catalog.get("additive", row["additive"]).name,
        )
        records.append(
            {
                "reaction_index": space.index(conditions),
                "plate": int(row["plate"]),
                "aryl_halide": conditions.aryl_halide,
                "ligand": conditions.ligand,
                "base": conditions.base,
                "additive": conditions.additive,
                "yield": float(row["yield"]),
            }
        )

    reactions = pd.DataFrame(records, columns=COLUMNS)
    if not reactions["yield"].between(0, 100).all():
        raise ValueError("yields must be within 0-100%")
    if reactions["reaction_index"].duplicated().any():
        raise ValueError("the same reaction appears more than once")
    return reactions.sort_values("reaction_index", ignore_index=True)


def split_reactions(
    reactions: pd.DataFrame, test_size: float, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Randomly split reactions into train and test sets, reproducibly."""
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1")
    test = reactions.sample(frac=test_size, random_state=seed)
    train = reactions.drop(index=test.index)
    return (
        train.sort_values("reaction_index", ignore_index=True),
        test.sort_values("reaction_index", ignore_index=True),
    )


def main() -> None:
    params = load_params("prepare")
    raw = load_plates(PLATES_DIR)
    reactions = clean_reactions(raw, ReagentCatalog.default())
    train, test = split_reactions(reactions, params["test_size"], params["seed"])

    PREPARED_DIR.mkdir(parents=True, exist_ok=True)
    # LF line endings on every OS, so the files and their DVC hashes are the
    # same on Windows and Linux.
    train.to_csv(TRAIN_PATH, index=False, lineterminator="\n")
    test.to_csv(TEST_PATH, index=False, lineterminator="\n")

    summary = {
        "plates": sorted(int(plate) for plate in reactions["plate"].unique()),
        "wells": len(raw),
        "reactions": len(reactions),
        "train": len(train),
        "test": len(test),
    }
    SUMMARY_PATH.write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(
        f"Plates {summary['plates']}: {summary['wells']} wells, "
        f"{summary['reactions']} complete reactions "
        f"({summary['train']} train / {summary['test']} test)"
    )


if __name__ == "__main__":
    main()
