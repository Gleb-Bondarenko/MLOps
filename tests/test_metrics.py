import math

import pytest

from hte_lab.metrics import top_fraction_recall, top_indices

pytestmark = pytest.mark.unit

YIELDS = [12.0, 85.5, 3.1, 47.0, 91.2, 0.0, 33.3, 78.9, 5.5, 60.4]


def test_top_indices_picks_best_reactions() -> None:
    assert top_indices(YIELDS, fraction=0.2) == {4, 1}


def test_top_indices_rounds_up() -> None:
    # 5% of 10 reactions is 0.5, so one reaction still counts as top.
    assert top_indices(YIELDS, fraction=0.05) == {4}


def test_top_indices_breaks_ties_by_index() -> None:
    assert top_indices([50.0, 50.0, 10.0], fraction=0.3) == {0}


def test_recall_none_found() -> None:
    assert top_fraction_recall(YIELDS, [0, 2, 5], fraction=0.2) == 0.0


def test_recall_half_found() -> None:
    assert top_fraction_recall(YIELDS, [0, 4, 6], fraction=0.2) == 0.5


def test_recall_all_found_ignores_repeats() -> None:
    assert top_fraction_recall(YIELDS, [1, 4, 4, 1], fraction=0.2) == 1.0


def test_recall_with_nothing_tested() -> None:
    assert top_fraction_recall(YIELDS, [], fraction=0.2) == 0.0


@pytest.mark.parametrize("fraction", [0.0, -0.1, 1.5])
def test_invalid_fraction(fraction: float) -> None:
    with pytest.raises(ValueError):
        top_indices(YIELDS, fraction=fraction)


def test_empty_yields() -> None:
    with pytest.raises(ValueError):
        top_indices([])


@pytest.mark.parametrize("bad", [math.nan, math.inf])
def test_non_finite_yield(bad: float) -> None:
    with pytest.raises(ValueError):
        top_indices([10.0, bad, 30.0])


@pytest.mark.parametrize("index", [-1, 10])
def test_index_outside_search_space(index: int) -> None:
    with pytest.raises(ValueError):
        top_fraction_recall(YIELDS, [index])
