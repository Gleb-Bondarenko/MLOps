"""Profile the training loop: where the time goes, what allocates memory,
and whether the gradients are healthy.

The profiler runs the pipeline's own training step (``hte_lab.model``) on the
real training data and the settings from params.yaml. It is a diagnostic, not
a pipeline stage: its reports go to profiling/, which Git ignores.

Run as ``python -m hte_lab.profiling``; ``--batch-size`` overrides the batch
size to see how the split of time changes with it.
"""

import argparse
import json
import math
import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.profiler import ProfilerActivity, profile, record_function, schedule

from hte_lab.features import ReagentEncoder
from hte_lab.model import PHASES, TrainConfig, TrainingSetup, make_training, train_step
from hte_lab.pipeline.config import TRAIN_PATH, load_params, read_table
from hte_lab.reagents import ReagentCatalog

DATA_PHASE = "data_loading"
STEP_EVENT = "ProfilerStep*"
REPORT_DIR = Path("profiling")

Batch = tuple[torch.Tensor, torch.Tensor]


@dataclass(frozen=True)
class ProfilePlan:
    """Which training steps the profiler records.

    wait: steps run without recording while the loop settles.
    warmup: steps recorded and then discarded; the first recorded steps pay
        the profiler's one-off start-up cost.
    active: steps whose measurements go into the report.
    """

    wait: int = 2
    warmup: int = 3
    active: int = 10

    def __post_init__(self) -> None:
        if self.wait < 0 or self.warmup < 0:
            raise ValueError("wait and warmup must not be negative")
        if self.active < 1:
            raise ValueError("at least one active step is needed")

    @property
    def steps(self) -> int:
        """Training steps the profiled run takes in total."""
        return self.wait + self.warmup + self.active


@dataclass(frozen=True)
class ProfileReport:
    """What one profiling run found. Times are milliseconds per step."""

    batch_size: int
    plan: ProfilePlan
    phase_ms: dict[str, float]
    step_ms: float
    plain_step_ms: float
    profiled_step_ms: float
    gradient_norms: dict[str, float]
    non_finite: list[str]

    @property
    def overhead(self) -> float:
        """How many times slower a step is while the profiler records."""
        return self.profiled_step_ms / self.plain_step_ms


def batches(setup: TrainingSetup) -> Iterator[Batch]:
    """Training batches without end: epoch after epoch, as in training."""
    while True:
        yield from setup.loader


def run_steps(
    setup: TrainingSetup,
    stream: Iterator[Batch],
    steps: int,
    after_step: Callable[[], None] | None = None,
) -> None:
    """Run ``steps`` training steps, labelling the fetch of every batch."""
    setup.network.train()
    for _ in range(steps):
        with record_function(DATA_PHASE):
            batch_features, batch_targets = next(stream)
        train_step(setup, batch_features, batch_targets)
        if after_step is not None:
            after_step()


def time_steps(setup: TrainingSetup, steps: int, settle: int = 3) -> float:
    """Seconds per step without the profiler, after a few settling steps."""
    stream = batches(setup)
    run_steps(setup, stream, settle)
    start = time.perf_counter()
    run_steps(setup, stream, steps)
    return (time.perf_counter() - start) / steps


def gradient_norms(network: nn.Module) -> dict[str, float]:
    """L2 norm of every parameter's gradient after the last backward pass.

    ``total`` is the norm of all gradients together, the number gradient
    clipping would look at. Parameters without a gradient are left out.
    """
    norms = {
        name: float(parameter.grad.norm())
        for name, parameter in network.named_parameters()
        if parameter.grad is not None
    }
    norms["total"] = math.sqrt(sum(value**2 for value in norms.values()))
    return norms


def non_finite_gradients(network: nn.Module) -> list[str]:
    """Names of parameters whose gradient holds a NaN or an infinity."""
    return [
        name
        for name, parameter in network.named_parameters()
        if parameter.grad is not None and not bool(torch.isfinite(parameter.grad).all())
    ]


def phase_times(
    events: Iterable[Any], active_steps: int
) -> tuple[dict[str, float], float]:
    """Milliseconds per step of every labelled phase, and of the whole step.

    ``events`` are the profiler's averaged events; their times are totals over
    the active steps, in microseconds. ``other`` is the part of a step outside
    the labels: zeroing gradients, reading the loss, the loop itself.
    """
    totals = {event.key: event.cpu_time_total for event in events}
    per_step = {
        phase: totals.get(phase, 0.0) / active_steps / 1000
        for phase in (DATA_PHASE, *PHASES)
    }
    step_ms = totals.get(STEP_EVENT, 0.0) / active_steps / 1000
    per_step["other"] = max(step_ms - sum(per_step.values()), 0.0)
    return per_step, step_ms


def profile_training(
    features: np.ndarray,
    yields: np.ndarray,
    config: TrainConfig,
    plan: ProfilePlan,
    output_dir: Path,
) -> ProfileReport:
    """Time training with and without the profiler and write its reports.

    Writes to ``output_dir``: trace.json (open in chrome://tracing or
    https://ui.perfetto.dev), the operations that take the most time
    (cpu_table.txt) and allocate the most memory (memory_table.txt), and the
    report as report.json.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    plain_seconds = time_steps(make_training(features, yields, config), plan.steps)

    setup = make_training(features, yields, config)
    stream = batches(setup)
    trace_path = output_dir / "trace.json"
    start = time.perf_counter()
    with profile(
        activities=[ProfilerActivity.CPU],
        schedule=schedule(
            wait=plan.wait, warmup=plan.warmup, active=plan.active, repeat=1
        ),
        on_trace_ready=lambda prof: prof.export_chrome_trace(str(trace_path)),
        profile_memory=True,
        record_shapes=True,
    ) as prof:
        run_steps(setup, stream, plan.steps, after_step=prof.step)
    profiled_seconds = (time.perf_counter() - start) / plan.steps

    events = prof.key_averages()
    for name, sort_by in (
        ("cpu_table.txt", "self_cpu_time_total"),
        ("memory_table.txt", "self_cpu_memory_usage"),
    ):
        table = events.table(sort_by=sort_by, row_limit=20)
        (output_dir / name).write_text(table + "\n", encoding="utf-8", newline="\n")

    phase_ms, step_ms = phase_times(events, plan.active)
    report = ProfileReport(
        batch_size=config.batch_size,
        plan=plan,
        phase_ms=phase_ms,
        step_ms=step_ms,
        plain_step_ms=plain_seconds * 1000,
        profiled_step_ms=profiled_seconds * 1000,
        gradient_norms=gradient_norms(setup.network),
        non_finite=non_finite_gradients(setup.network),
    )
    (output_dir / "report.json").write_text(
        json.dumps({**asdict(report), "overhead": report.overhead}, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return report


def format_report(report: ProfileReport) -> str:
    """The report as plain text for the terminal."""
    plan = report.plan
    lines = [
        f"Batch size {report.batch_size}; profiled {plan.active} steps "
        f"after {plan.wait} waiting and {plan.warmup} warm-up steps.",
        "",
        f"{'phase':<16}{'ms/step':>10}{'share':>9}",
    ]
    for phase, ms in report.phase_ms.items():
        share = ms / report.step_ms if report.step_ms else 0.0
        lines.append(f"{phase:<16}{ms:>10.3f}{share:>9.1%}")
    lines += [
        f"{'step':<16}{report.step_ms:>10.3f}",
        "",
        f"Without the profiler {report.plain_step_ms:.3f} ms/step, with it "
        f"{report.profiled_step_ms:.3f} ms/step ({report.overhead:.1f}x slower).",
        f"Gradient norm after the last step: {report.gradient_norms['total']:.4g}; "
        "non-finite gradients: " + (", ".join(report.non_finite) or "none") + ".",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Profile the MLP training loop.")
    parser.add_argument("--wait", type=int, default=ProfilePlan.wait)
    parser.add_argument("--warmup", type=int, default=ProfilePlan.warmup)
    parser.add_argument("--active", type=int, default=ProfilePlan.active)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--output-dir", type=Path, default=REPORT_DIR)
    args = parser.parse_args(argv)

    config = TrainConfig.from_params(load_params("mlp"))
    if args.batch_size is not None:
        config = replace(config, batch_size=args.batch_size)
    train = read_table(TRAIN_PATH)
    features = ReagentEncoder(ReagentCatalog.default()).encode(train)
    yields = train["yield"].to_numpy()

    report = profile_training(
        features,
        yields,
        config,
        ProfilePlan(wait=args.wait, warmup=args.warmup, active=args.active),
        args.output_dir,
    )
    print(format_report(report))
    print(f"\nReports written to {args.output_dir}/")


if __name__ == "__main__":
    main()
