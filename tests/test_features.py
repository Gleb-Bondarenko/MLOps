import numpy as np
import pandas as pd
import pytest

from hte_lab.features import ReagentEncoder
from hte_lab.reagents import ReagentCatalog

pytestmark = pytest.mark.unit


@pytest.fixture
def encoder() -> ReagentEncoder:
    return ReagentEncoder(ReagentCatalog.default())


def one_reaction(**overrides: str) -> pd.DataFrame:
    reaction = {
        "aryl_halide": "2-bromopyridine",
        "ligand": "XPhos",
        "base": "MTBD",
        "additive": "3-methylisoxazole",
    }
    return pd.DataFrame([{**reaction, **overrides}])


def test_one_feature_per_reagent(encoder: ReagentEncoder) -> None:
    assert encoder.n_features == 45
    assert encoder.feature_names[0] == "aryl_halide=1-chloro-4-(trifluoromethyl)benzene"
    assert encoder.feature_names[15] == "ligand=XPhos"


def test_encoding_sets_one_feature_per_role(encoder: ReagentEncoder) -> None:
    features = encoder.encode(one_reaction())
    assert features.shape == (1, 45)
    assert features.dtype == np.float32
    hot = [encoder.feature_names[i] for i in np.flatnonzero(features[0])]
    assert hot == [
        "aryl_halide=2-bromopyridine",
        "ligand=XPhos",
        "base=MTBD",
        "additive=3-methylisoxazole",
    ]


def test_encoding_ignores_case_and_whitespace(encoder: ReagentEncoder) -> None:
    typed = encoder.encode(one_reaction(ligand=" xphos ", base="mtbd"))
    np.testing.assert_array_equal(typed, encoder.encode(one_reaction()))


def test_encoding_several_reactions(encoder: ReagentEncoder) -> None:
    table = pd.concat([one_reaction(), one_reaction(ligand="AdBrettPhos")])
    features = encoder.encode(table)
    assert features.shape == (2, 45)
    np.testing.assert_array_equal(features.sum(axis=1), [4.0, 4.0])


def test_empty_table(encoder: ReagentEncoder) -> None:
    assert encoder.encode(one_reaction().iloc[:0]).shape == (0, 45)


def test_unknown_reagent(encoder: ReagentEncoder) -> None:
    with pytest.raises(KeyError):
        encoder.encode(one_reaction(ligand="SPhos"))


def test_missing_column(encoder: ReagentEncoder) -> None:
    with pytest.raises(KeyError):
        encoder.encode(one_reaction().drop(columns="base"))
