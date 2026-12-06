import pytest

from hte_lab.cli import main

pytestmark = pytest.mark.unit


def test_main_prints_recall(capsys: pytest.CaptureFixture[str]) -> None:
    main()
    output = capsys.readouterr().out
    assert "Tested 3 of 10 reactions" in output
    assert "Top-20% recall: 0.50" in output
