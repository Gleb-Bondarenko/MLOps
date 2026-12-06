"""Turn reactions into numeric model inputs.

Every reaction is described by four reagents. The encoder gives each reagent
of the catalog one position in a vector and sets the positions of the
reaction's four reagents to 1: 15 + 4 + 3 + 23 = 45 features, four of them
equal to 1.
"""

import numpy as np
import pandas as pd

from hte_lab.reagents import ROLES, ReagentCatalog


class ReagentEncoder:
    """One-hot encoding of the four reagents of a reaction, in catalog order."""

    def __init__(self, catalog: ReagentCatalog) -> None:
        self._catalog = catalog
        self._offsets: dict[str, int] = {}
        self._positions: dict[str, dict[str, int]] = {}
        self.feature_names: list[str] = []
        for role in ROLES:
            names = catalog.names(role)
            self._offsets[role] = len(self.feature_names)
            self._positions[role] = {name: i for i, name in enumerate(names)}
            self.feature_names.extend(f"{role}={name}" for name in names)

    @property
    def n_features(self) -> int:
        return len(self.feature_names)

    def encode(self, reactions: pd.DataFrame) -> np.ndarray:
        """Encode a table with one column per reagent role.

        Returns:
            A float32 array of shape ``(len(reactions), n_features)``.

        Raises:
            KeyError: If a reagent is not in the catalog or a column is missing.
        """
        features = np.zeros((len(reactions), self.n_features), dtype=np.float32)
        for role in ROLES:
            for row, name in enumerate(reactions[role]):
                canonical = self._catalog.get(role, str(name)).name
                column = self._offsets[role] + self._positions[role][canonical]
                features[row, column] = 1.0
        return features
