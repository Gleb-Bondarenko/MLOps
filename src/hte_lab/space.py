"""Search space of the screen: every combination of the four reagent roles.

Each combination gets a stable integer index, so a campaign can store the
reactions it has tested as plain indices, and metrics such as
:func:`hte_lab.metrics.top_fraction_recall` can work with them directly.
"""

import itertools
import math
from collections.abc import Iterator
from dataclasses import dataclass

from hte_lab.reagents import ROLES, ReagentCatalog


@dataclass(frozen=True)
class Conditions:
    """Reagents of one reaction, one per role."""

    aryl_halide: str
    ligand: str
    base: str
    additive: str


class ReactionSpace:
    """All reagent combinations of a catalog, in a fixed order.

    The order is aryl halide, then ligand, then base, then additive, with the
    additive changing fastest. Index ``i`` and ``space[i]`` always refer to the
    same reaction for the same catalog.
    """

    def __init__(self, catalog: ReagentCatalog) -> None:
        self._catalog = catalog
        self._names = [catalog.names(role) for role in ROLES]
        self._positions = [
            {name: position for position, name in enumerate(names)}
            for names in self._names
        ]

    def __len__(self) -> int:
        return math.prod(len(names) for names in self._names)

    def __iter__(self) -> Iterator[Conditions]:
        for combination in itertools.product(*self._names):
            yield Conditions(*combination)

    def __getitem__(self, index: int) -> Conditions:
        """Conditions of the reaction with the given index."""
        if not 0 <= index < len(self):
            raise IndexError(f"index {index} is outside the reaction space")
        names: list[str] = []
        for role_names in reversed(self._names):
            index, position = divmod(index, len(role_names))
            names.append(role_names[position])
        return Conditions(*reversed(names))

    def index(self, conditions: Conditions) -> int:
        """Index of the reaction with the given conditions.

        Raises:
            KeyError: If any reagent is not in the catalog.
        """
        index = 0
        for role, names, positions in zip(
            ROLES, self._names, self._positions, strict=True
        ):
            reagent = self._catalog.get(role, getattr(conditions, role))
            index = index * len(names) + positions[reagent.name]
        return index
