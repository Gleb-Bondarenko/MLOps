"""Unit tests of the tracking helpers; none of them touches MLflow."""

import getpass
import hashlib
import subprocess
from pathlib import Path

import numpy as np
import pytest

from hte_lab import tracking
from hte_lab.plots import save_parity_plot

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("value", "enabled"),
    [("on", True), ("1", True), ("off", False), ("0", False), (" False ", False)],
)
def test_tracking_switch(
    monkeypatch: pytest.MonkeyPatch, value: str, enabled: bool
) -> None:
    monkeypatch.setenv("HTE_LAB_TRACKING", value)
    assert tracking.tracking_enabled() is enabled


def test_tracking_is_on_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HTE_LAB_TRACKING", raising=False)
    assert tracking.tracking_enabled()


def test_run_name(monkeypatch: pytest.MonkeyPatch) -> None:
    assert tracking.run_name("mlp") == "mlp"
    monkeypatch.setenv("HTE_LAB_RUN_NAME", "wide-net")
    assert tracking.run_name("mlp") == "mlp-wide-net"


def test_run_name_inside_a_dvc_experiment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DVC_EXP_NAME", "moony-lees")
    assert tracking.run_name("mlp") == "mlp-moony-lees"
    assert tracking.experiment_tags() == {"dvc.experiment": "moony-lees"}
    monkeypatch.setenv("HTE_LAB_RUN_NAME", "wide-net")
    assert tracking.run_name("mlp") == "mlp-wide-net"  # an explicit label wins


def test_no_experiment_tag_outside_dvc() -> None:
    assert tracking.experiment_tags() == {}


def test_store_and_experiment_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    assert tracking.tracking_uri() == tracking.DEFAULT_TRACKING_URI
    assert tracking.experiment_name() == tracking.EXPERIMENT_NAME
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "sqlite:///elsewhere.db")
    monkeypatch.setenv("MLFLOW_EXPERIMENT_NAME", "dropout-seeds")
    assert tracking.tracking_uri() == "sqlite:///elsewhere.db"
    assert tracking.experiment_name() == "dropout-seeds"


def test_flatten_params() -> None:
    params = {"hidden_sizes": [128, 64], "dropout": 0.1, "seed": 42}
    assert tracking.flatten_params(params, "mlp") == {
        "mlp.hidden_sizes": "128,64",
        "mlp.dropout": "0.1",
        "mlp.seed": "42",
    }


def test_file_md5(tmp_path: Path) -> None:
    path = tmp_path / "data.csv"
    path.write_bytes(b"a,b\n1,2\n")
    assert tracking.file_md5(path) == hashlib.md5(b"a,b\n1,2\n").hexdigest()


def test_data_tags(tmp_path: Path) -> None:
    pointer = tmp_path / "plates.dvc"
    pointer.write_text(
        "outs:\n- md5: abc123.dir\n  size: 10\n  nfiles: 1\n  path: plates\n",
        encoding="utf-8",
    )
    train = tmp_path / "train.csv"
    train.write_bytes(b"x\n")
    tags = tracking.data_tags(pointer, {"train": train})
    assert tags == {
        "data.plates.md5": "abc123.dir",
        "data.train.md5": hashlib.md5(b"x\n").hexdigest(),
    }


def test_data_tags_without_dvc_pointer(tmp_path: Path) -> None:
    assert tracking.data_tags(tmp_path / "missing.dvc", {}) == {}


def test_git_tags_in_this_repository() -> None:
    tags = tracking.git_tags()
    assert len(tags["git.commit"]) == 40
    assert tags["git.dirty"] in {"true", "false"}


def test_git_tags_without_git(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_git(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        raise FileNotFoundError("git")

    monkeypatch.setattr(subprocess, "run", no_git)
    assert set(tracking.git_tags().values()) == {"unknown"}


def test_container_records_the_commit_it_was_built_from(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def no_git(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        raise FileNotFoundError("git")

    monkeypatch.setattr(subprocess, "run", no_git)
    monkeypatch.setenv("HTE_LAB_GIT_COMMIT", "3247769abc")
    tags = tracking.git_tags()
    assert tags["git.commit"] == "3247769abc"
    assert tags["git.branch"] == "unknown"


def test_run_author_comes_from_git(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_git(args: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        assert args == ["git", "config", "user.name"]
        return subprocess.CompletedProcess(args, 0, stdout="Gleb Bondarenko\n")

    monkeypatch.setattr(subprocess, "run", fake_git)
    assert tracking.run_author() == "Gleb Bondarenko"


def test_run_author_falls_back_to_os_user(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_git(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        raise FileNotFoundError("git")

    monkeypatch.setattr(subprocess, "run", no_git)
    monkeypatch.setattr(getpass, "getuser", lambda: "os-user")
    assert tracking.run_author() == "os-user"


def test_parity_plot_is_a_png(tmp_path: Path) -> None:
    path = tmp_path / "plots" / "parity.png"
    actual = np.array([10.0, 50.0, 90.0])
    save_parity_plot(actual, actual + 2.0, path, title="test")
    assert path.read_bytes().startswith(b"\x89PNG")
