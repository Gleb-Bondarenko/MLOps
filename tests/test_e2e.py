"""End-to-end test: run the real dvc.yaml pipeline from raw plates to metrics.

The commands are read from dvc.yaml itself and run as separate processes, the
way DVC runs them, so a broken stage command or a missing output fails here.
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.e2e

ROOT = Path(__file__).resolve().parents[1]


def declared_files(stage: dict) -> list[str]:
    """Paths of every output, metrics and plots file a stage declares."""
    entries = stage.get("outs", []) + stage.get("metrics", [])
    entries += stage.get("plots", [])
    return [entry if isinstance(entry, str) else next(iter(entry)) for entry in entries]


def test_dvc_pipeline_runs_end_to_end(project_dir: Path) -> None:
    stages = yaml.safe_load((ROOT / "dvc.yaml").read_text(encoding="utf-8"))["stages"]

    for name, stage in stages.items():
        command = stage["cmd"].split()
        assert command[:3] == ["uv", "run", "python"], name
        result = subprocess.run(
            [sys.executable, *command[3:]],
            cwd=project_dir,
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, f"stage {name} failed:\n{result.stderr}"
        for path in declared_files(stage):
            assert (project_dir / path).exists(), f"stage {name} did not write {path}"

    baseline = json.loads((project_dir / "metrics/baseline.json").read_text())
    mlp = json.loads((project_dir / "metrics/mlp.json").read_text())
    assert baseline.keys() == mlp.keys()
