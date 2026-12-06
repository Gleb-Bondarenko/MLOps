import pandas as pd
import pytest

from hte_lab.pipeline.evaluate import evaluate
from hte_lab.pipeline.train import build_model
from hte_lab.reagents import ReagentCatalog
from hte_lab.space import ReactionSpace

pytestmark = pytest.mark.unit

LIGAND_EFFECT = {
    "XPhos": 5.0,
    "t-BuXPhos": 15.0,
    "t-BuBrettPhos": 30.0,
    "AdBrettPhos": 40.0,
}
BASE_EFFECT = {"P2Et": 20.0, "BTMG": 10.0, "MTBD": 0.0}


def additive_reactions() -> pd.DataFrame:
    """Reactions whose yield is exactly a sum of ligand and base effects."""
    space = ReactionSpace(ReagentCatalog.default())
    rows = [
        {
            "aryl_halide": c.aryl_halide,
            "ligand": c.ligand,
            "base": c.base,
            "additive": c.additive,
            "yield": LIGAND_EFFECT[c.ligand] + BASE_EFFECT[c.base],
        }
        for c in (space[i] for i in range(0, len(space), 7))
    ]
    return pd.DataFrame(rows)


def test_baseline_learns_additive_effects() -> None:
    data = additive_reactions()
    train, test = data.iloc[::2], data.iloc[1::2]
    model = build_model(alpha=0.01).fit(train.drop(columns="yield"), train["yield"])
    metrics = evaluate(model, test, top_fraction=0.1)
    assert metrics["r2"] > 0.99
    assert metrics["rmse"] < 1.0


def test_evaluate_reports_all_metrics() -> None:
    data = additive_reactions()
    model = build_model(alpha=1.0).fit(data.drop(columns="yield"), data["yield"])
    metrics = evaluate(model, data, top_fraction=0.1)
    assert set(metrics) == {"rmse", "mae", "r2", "top_recall"}
    assert 0.0 <= metrics["top_recall"] <= 1.0


def test_model_ignores_unknown_reagents() -> None:
    data = additive_reactions()
    model = build_model(alpha=1.0).fit(data.drop(columns="yield"), data["yield"])
    unseen = data.drop(columns="yield").iloc[[0]].assign(ligand="SPhos")
    assert model.predict(unseen).shape == (1,)


@pytest.mark.parametrize("alpha", [0.1, 10.0])
def test_build_model_sets_alpha(alpha: float) -> None:
    assert build_model(alpha).named_steps["ridge"].alpha == alpha
