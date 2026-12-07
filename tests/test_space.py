import pytest

from hte_lab.reagents import ReagentCatalog
from hte_lab.space import Conditions, ReactionSpace

pytestmark = pytest.mark.unit


@pytest.fixture
def space() -> ReactionSpace:
    return ReactionSpace(ReagentCatalog.default())


def test_space_size(space: ReactionSpace) -> None:
    assert len(space) == 15 * 4 * 3 * 23


def test_iteration_covers_every_combination_once(space: ReactionSpace) -> None:
    combinations = list(space)
    assert len(combinations) == len(space)
    assert len(set(combinations)) == len(space)


def test_first_reaction(space: ReactionSpace) -> None:
    assert space[0] == Conditions(
        aryl_halide="1-chloro-4-(trifluoromethyl)benzene",
        ligand="XPhos",
        base="P2Et",
        additive="4-phenylisoxazole",
    )


def test_additive_changes_fastest(space: ReactionSpace) -> None:
    assert space[1].additive == "5-phenylisoxazole"
    assert space[1].base == space[0].base


def test_index_and_getitem_are_inverse(space: ReactionSpace) -> None:
    for i in (0, 1, 22, 23, 1000, len(space) - 1):
        assert space.index(space[i]) == i


def test_iteration_order_matches_index(space: ReactionSpace) -> None:
    for i, conditions in enumerate(space):
        if i % 500 == 0:
            assert space.index(conditions) == i


@pytest.mark.parametrize("index", [-1, 15 * 4 * 3 * 23])
def test_getitem_outside_space(space: ReactionSpace, index: int) -> None:
    with pytest.raises(IndexError):
        space[index]


def test_index_of_unknown_reagent(space: ReactionSpace) -> None:
    conditions = Conditions(
        aryl_halide="2-bromopyridine",
        ligand="SPhos",
        base="MTBD",
        additive="3-methylisoxazole",
    )
    with pytest.raises(KeyError):
        space.index(conditions)


def test_index_accepts_names_in_any_case(space: ReactionSpace) -> None:
    typed = Conditions(
        aryl_halide=" 2-Bromopyridine",
        ligand="xphos",
        base="mtbd ",
        additive="3-METHYLISOXAZOLE",
    )
    canonical = Conditions(
        aryl_halide="2-bromopyridine",
        ligand="XPhos",
        base="MTBD",
        additive="3-methylisoxazole",
    )
    assert space.index(typed) == space.index(canonical)
