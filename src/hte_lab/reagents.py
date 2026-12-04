"""Catalog of the reagents used in the Buchwald-Hartwig HTE screen.

Every reaction in the screen combines one reagent of each role: an aryl
halide, a ligand, a base and an isoxazole additive. The catalog maps reagent
names to their SMILES and is the single source of truth for which reagents
exist.
"""

import csv
from collections.abc import Iterable
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Self

ROLES = ("aryl_halide", "ligand", "base", "additive")


@dataclass(frozen=True)
class Reagent:
    """One reagent of the screen."""

    role: str
    name: str
    smiles: str


class ReagentCatalog:
    """Reagents of the screen grouped by role, in a fixed order."""

    def __init__(self, reagents: Iterable[Reagent]) -> None:
        self._by_role: dict[str, dict[str, Reagent]] = {role: {} for role in ROLES}
        self._lookup: dict[str, dict[str, Reagent]] = {role: {} for role in ROLES}
        for reagent in reagents:
            if reagent.role not in self._by_role:
                raise ValueError(f"unknown role: {reagent.role!r}")
            if not reagent.name or not reagent.smiles:
                raise ValueError(f"reagent without name or SMILES: {reagent!r}")
            key = _normalize(reagent.name)
            if key in self._lookup[reagent.role]:
                raise ValueError(f"duplicate {reagent.role}: {reagent.name!r}")
            self._by_role[reagent.role][reagent.name] = reagent
            self._lookup[reagent.role][key] = reagent

    @classmethod
    def from_csv(cls, path: str | Path) -> Self:
        """Load a catalog from a CSV file with columns role, name, smiles."""
        with open(path, encoding="utf-8", newline="") as file:
            return cls(_read_reagents(file))

    @classmethod
    def default(cls) -> Self:
        """Load the catalog of the original screen shipped with the package."""
        source = resources.files("hte_lab").joinpath("resources/reagents.csv")
        text = source.read_text(encoding="utf-8")
        return cls(_read_reagents(text.splitlines()))

    def names(self, role: str) -> list[str]:
        """Names of all reagents of one role, in catalog order."""
        return list(self._reagents_of(role))

    def get(self, role: str, name: str) -> Reagent:
        """Find a reagent by role and name.

        Names match regardless of letter case and extra whitespace, so
        ``" xphos "`` finds ``"XPhos"``.

        Raises:
            KeyError: If the role or the reagent is unknown.
        """
        self._reagents_of(role)
        reagent = self._lookup[role].get(_normalize(name))
        if reagent is None:
            raise KeyError(f"unknown {role}: {name!r}")
        return reagent

    def __len__(self) -> int:
        return sum(len(reagents) for reagents in self._by_role.values())

    def _reagents_of(self, role: str) -> dict[str, Reagent]:
        if role not in self._by_role:
            raise KeyError(f"unknown role: {role!r}")
        return self._by_role[role]


def _normalize(name: str) -> str:
    """Collapse whitespace and ignore letter case when comparing names."""
    return " ".join(name.split()).casefold()


def _read_reagents(lines: Iterable[str]) -> list[Reagent]:
    return [
        Reagent(role=row["role"], name=row["name"], smiles=row["smiles"])
        for row in csv.DictReader(lines)
    ]
