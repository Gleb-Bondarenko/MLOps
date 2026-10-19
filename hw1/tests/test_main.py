import pytest

from mlops_hw1.main import calculate_ph


def test_acidic_solution() -> None:
    assert calculate_ph(1e-3) == pytest.approx(3.0)


def test_neutral_water() -> None:
    assert calculate_ph(1e-7) == pytest.approx(7.0)


def test_basic_solution() -> None:
    assert calculate_ph(1e-9) == pytest.approx(9.0)


def test_zero_concentration() -> None:
    with pytest.raises(ValueError):
        calculate_ph(0.0)


def test_negative_concentration() -> None:
    with pytest.raises(ValueError):
        calculate_ph(-1e-7)
