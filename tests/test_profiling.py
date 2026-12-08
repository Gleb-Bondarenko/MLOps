"""Tests of the training profiler and the debug run."""

import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from hte_lab import debug, profiling
from hte_lab.model import TrainConfig, make_training
from hte_lab.pipeline import prepare
from hte_lab.profiling import DATA_PHASE, STEP_EVENT, ProfilePlan

TINY = TrainConfig(hidden_sizes=(8,), dropout=0.0, batch_size=16, epochs=1)
SHORT = ProfilePlan(wait=1, warmup=1, active=3)


def toy_data(n: int = 64) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    features = rng.integers(0, 2, size=(n, 10)).astype(np.float32)
    return features, 20.0 + 50.0 * features[:, 0]


@pytest.mark.unit
class TestPieces:
    @pytest.mark.parametrize("bad", [{"wait": -1}, {"warmup": -1}, {"active": 0}])
    def test_plan_rejects_invalid_values(self, bad: dict) -> None:
        with pytest.raises(ValueError):
            ProfilePlan(**bad)

    def test_plan_counts_all_steps(self) -> None:
        assert ProfilePlan(wait=2, warmup=3, active=10).steps == 15

    def test_batches_continue_past_one_epoch(self) -> None:
        setup = make_training(*toy_data(32), TINY)  # two batches per epoch
        stream = profiling.batches(setup)
        assert all(len(next(stream)[0]) == 16 for _ in range(5))

    def test_gradient_norms(self) -> None:
        setup = make_training(*toy_data(), TINY)
        profiling.run_steps(setup, profiling.batches(setup), steps=1)
        norms = profiling.gradient_norms(setup.network)
        names = {name for name, _ in setup.network.named_parameters()}
        assert set(norms) == names | {"total"}
        assert norms["total"] == pytest.approx(
            math.sqrt(sum(norms[name] ** 2 for name in names))
        )
        assert profiling.non_finite_gradients(setup.network) == []

    def test_non_finite_gradient_is_found(self) -> None:
        setup = make_training(*toy_data(), TINY)
        profiling.run_steps(setup, profiling.batches(setup), steps=1)
        first = setup.network.layers[0]
        assert isinstance(first, torch.nn.Linear) and first.bias.grad is not None
        first.bias.grad[0] = float("nan")
        assert profiling.non_finite_gradients(setup.network) == ["layers.0.bias"]

    def test_phase_times(self) -> None:
        events = [
            SimpleNamespace(key=STEP_EVENT, cpu_time_total=10_000.0),
            SimpleNamespace(key=DATA_PHASE, cpu_time_total=4_000.0),
            SimpleNamespace(key="forward", cpu_time_total=2_000.0),
            SimpleNamespace(key="backward", cpu_time_total=2_000.0),
            SimpleNamespace(key="optimizer_step", cpu_time_total=1_000.0),
            SimpleNamespace(key="aten::addmm", cpu_time_total=999.0),
        ]
        phases, step_ms = profiling.phase_times(events, active_steps=2)
        assert step_ms == pytest.approx(5.0)  # 10 000 us over 2 steps
        assert phases == pytest.approx(
            {
                DATA_PHASE: 2.0,
                "forward": 1.0,
                "backward": 1.0,
                "optimizer_step": 0.5,
                "other": 0.5,
            }
        )


@pytest.mark.integration
def test_profile_training_writes_reports(tmp_path: Path) -> None:
    report = profiling.profile_training(*toy_data(), TINY, SHORT, tmp_path)

    assert set(report.phase_ms) == {
        DATA_PHASE,
        "forward",
        "backward",
        "optimizer_step",
        "other",
    }
    assert report.phase_ms["forward"] > 0
    assert report.step_ms >= sum(report.phase_ms.values()) - 1e-9
    assert report.plain_step_ms > 0 and report.overhead > 0
    assert report.non_finite == []

    trace = json.loads((tmp_path / "trace.json").read_text(encoding="utf-8"))
    assert trace["traceEvents"]
    assert "Self CPU" in (tmp_path / "cpu_table.txt").read_text(encoding="utf-8")
    assert "CPU Mem" in (tmp_path / "memory_table.txt").read_text(encoding="utf-8")
    saved = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert saved["plan"] == {"wait": 1, "warmup": 1, "active": 3}
    assert "phase" in profiling.format_report(report)


@pytest.mark.integration
def test_profiling_command(project_dir: Path, capsys: pytest.CaptureFixture) -> None:
    prepare.main()
    profiling.main(
        ["--wait", "0", "--warmup", "1", "--active", "2", "--batch-size", "32"]
    )
    out = capsys.readouterr().out
    assert "Batch size 32" in out
    assert DATA_PHASE in out
    assert (project_dir / "profiling" / "report.json").exists()


@pytest.mark.integration
@pytest.mark.filterwarnings("ignore:Anomaly Detection has been enabled")
def test_debug_run_stops_at_breakpoint(
    project_dir: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    prepare.main()
    stops: list[bool] = []
    monkeypatch.setattr(sys, "breakpointhook", lambda *a, **k: stops.append(True))

    debug.main(["--epochs", "2", "--reactions", "64", "--breakpoint"])

    assert stops == [True]  # once, after the very first step
    out = capsys.readouterr().out
    assert "epoch 2: loss" in out
    assert "No anomalies" in out


@pytest.mark.integration
@pytest.mark.filterwarnings("ignore:Anomaly Detection has been enabled")
def test_debug_run_reports_a_nan_loss(
    project_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prepare.main()
    monkeypatch.setattr(debug, "train_step", lambda *args: torch.tensor(float("nan")))
    with pytest.raises(FloatingPointError, match="epoch 1, step 0"):
        debug.main(["--epochs", "1", "--reactions", "32"])
