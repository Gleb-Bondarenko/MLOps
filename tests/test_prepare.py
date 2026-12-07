from pathlib import Path

import pandas as pd
import pytest

from hte_lab.pipeline.prepare import clean_reactions, load_plates, split_reactions
from hte_lab.reagents import ReagentCatalog
from hte_lab.space import Conditions, ReactionSpace

pytestmark = pytest.mark.unit


@pytest.fixture
def catalog() -> ReagentCatalog:
    return ReagentCatalog.default()


def make_raw() -> pd.DataFrame:
    """Four wells: two complete reactions and two control wells."""
    return pd.DataFrame(
        {
            "plate": [1, 1, 1, 1],
            "aryl_halide": [
                "2-bromopyridine",
                "3-iodopyridine",
                None,
                "2-iodopyridine",
            ],
            "ligand": ["xphos", "AdBrettPhos", "XPhos", "XPhos"],
            "base": ["MTBD", "BTMG", "MTBD", "P2Et"],
            "additive": [
                "3-methylisoxazole",
                "benzo[d]isoxazole",
                "5-methylisoxazole",
                None,
            ],
            "yield": [42.0, 7.5, 0.0, 12.0],
        }
    )


def test_clean_keeps_complete_reactions_only(catalog: ReagentCatalog) -> None:
    reactions = clean_reactions(make_raw(), catalog)
    assert len(reactions) == 2


def test_clean_uses_catalog_spelling(catalog: ReagentCatalog) -> None:
    reactions = clean_reactions(make_raw(), catalog)
    assert set(reactions["ligand"]) == {"XPhos", "AdBrettPhos"}


def test_clean_adds_reaction_index(catalog: ReagentCatalog) -> None:
    reactions = clean_reactions(make_raw(), catalog)
    expected = ReactionSpace(catalog).index(
        Conditions(
            aryl_halide="2-bromopyridine",
            ligand="XPhos",
            base="MTBD",
            additive="3-methylisoxazole",
        )
    )
    row = reactions[reactions["aryl_halide"] == "2-bromopyridine"].iloc[0]
    assert row["reaction_index"] == expected
    assert reactions["reaction_index"].is_monotonic_increasing


def test_clean_rejects_unknown_reagent(catalog: ReagentCatalog) -> None:
    raw = make_raw()
    raw.loc[0, "ligand"] = "SPhos"
    with pytest.raises(KeyError):
        clean_reactions(raw, catalog)


def test_clean_rejects_yield_out_of_range(catalog: ReagentCatalog) -> None:
    raw = make_raw()
    raw.loc[0, "yield"] = 120.0
    with pytest.raises(ValueError, match="0-100"):
        clean_reactions(raw, catalog)


def test_clean_rejects_repeated_reaction(catalog: ReagentCatalog) -> None:
    raw = pd.concat([make_raw(), make_raw().iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="more than once"):
        clean_reactions(raw, catalog)


def make_reactions(n: int) -> pd.DataFrame:
    return pd.DataFrame(
        {"reaction_index": range(n), "yield": [float(i) for i in range(n)]}
    )


def test_split_sizes_and_no_overlap() -> None:
    train, test = split_reactions(make_reactions(100), test_size=0.2, seed=0)
    assert (len(train), len(test)) == (80, 20)
    assert set(train["reaction_index"]).isdisjoint(test["reaction_index"])


def test_split_is_reproducible() -> None:
    _, first = split_reactions(make_reactions(100), test_size=0.2, seed=7)
    _, second = split_reactions(make_reactions(100), test_size=0.2, seed=7)
    pd.testing.assert_frame_equal(first, second)


@pytest.mark.parametrize("test_size", [0.0, 1.0, 1.5])
def test_split_rejects_bad_test_size(test_size: float) -> None:
    with pytest.raises(ValueError):
        split_reactions(make_reactions(10), test_size=test_size, seed=0)


def test_load_plates_combines_files(tmp_path: Path) -> None:
    (tmp_path / "plate1.csv").write_text("plate,yield\n1,10.0\n", encoding="utf-8")
    (tmp_path / "plate2.csv").write_text(
        "plate,yield\n2,20.0\n2,30.0\n", encoding="utf-8"
    )
    raw = load_plates(tmp_path)
    assert list(raw["plate"]) == [1, 2, 2]


def test_load_plates_without_files(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_plates(tmp_path)
