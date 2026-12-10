"""Shared fixtures: synthetic plates and a temporary project directory.

The synthetic yields follow a known rule with one interaction between
reagents, so tests can check what the models learn without the real data.
"""

from pathlib import Path

import pandas as pd
import pytest

from hte_lab.reagents import ReagentCatalog
from hte_lab.space import ReactionSpace

FAST_PARAMS = """\
prepare:
  test_size: 0.25
  seed: 0
train:
  alpha: 1.0
mlp:
  hidden_sizes: [16]
  dropout: 0.0
  learning_rate: 0.01
  weight_decay: 0.0
  batch_size: 32
  epochs: 5
  seed: 0
evaluate:
  top_fraction: 0.1
"""

LIGAND_EFFECT = {
    "XPhos": 5.0,
    "t-BuXPhos": 15.0,
    "t-BuBrettPhos": 30.0,
    "AdBrettPhos": 40.0,
}
BASE_EFFECT = {"P2Et": 20.0, "BTMG": 10.0, "MTBD": 0.0}


def synthetic_yield(aryl_halide: str, ligand: str, base: str) -> float:
    value = 5.0 + LIGAND_EFFECT[ligand] + BASE_EFFECT[base]
    if "iodo" in aryl_halide and ligand == "AdBrettPhos":
        value += 25.0  # an interaction the additive baseline cannot learn
    return min(value, 100.0)


def make_plate(plate: int, offset: int, n_reactions: int) -> pd.DataFrame:
    """A plate of ``n_reactions`` complete reactions plus one control well.

    Plates with different ``offset`` (0-10) never share a reaction.
    """
    space = ReactionSpace(ReagentCatalog.default())
    rows = []
    for index in range(offset, len(space), 11)[:n_reactions]:
        c = space[index]
        rows.append(
            {
                "plate": plate,
                "aryl_halide": c.aryl_halide,
                "ligand": c.ligand,
                "base": c.base,
                "additive": c.additive,
                "yield": synthetic_yield(c.aryl_halide, c.ligand, c.base),
            }
        )
    control = {**rows[0], "additive": None, "yield": 0.0}
    return pd.DataFrame([*rows, control])


@pytest.fixture(autouse=True)
def isolated_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep tests independent of the shell they run in.

    Tracking is off unless a test turns it on, and the variables one sets for
    experiments (run label, MLflow store and experiment, DVC experiment name)
    and for the service (key, batch limit) are cleared, so a study or a key
    exported in the same terminal cannot leak in.
    """
    monkeypatch.setenv("HTE_LAB_TRACKING", "off")
    for name in (
        "HTE_LAB_RUN_NAME",
        "MLFLOW_TRACKING_URI",
        "MLFLOW_EXPERIMENT_NAME",
        "DVC_EXP_NAME",
        "HTE_LAB_GIT_COMMIT",
        "HTE_LAB_API_KEY",
        "HTE_LAB_MAX_REACTIONS",
    ):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def synthetic_reactions() -> pd.DataFrame:
    """300 complete reactions with synthetic yields."""
    table = pd.concat([make_plate(1, 0, 150), make_plate(2, 5, 150)])
    return table.dropna(subset=["additive"]).reset_index(drop=True)


@pytest.fixture
def project_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A temporary project root with fast params.yaml and two plates.

    The working directory is switched to it, because pipeline stages use
    paths relative to the project root, exactly as DVC runs them.
    """
    (tmp_path / "params.yaml").write_text(FAST_PARAMS, encoding="utf-8")
    plates = tmp_path / "data" / "plates"
    plates.mkdir(parents=True)
    for plate, offset in ((1, 0), (2, 5)):
        make_plate(plate, offset, 150).to_csv(
            plates / f"plate{plate}.csv", index=False, lineterminator="\n"
        )
    monkeypatch.chdir(tmp_path)
    return tmp_path
