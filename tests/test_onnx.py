"""Tests of the ONNX export and of serving the graph without PyTorch."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import onnx
import pandas as pd
import pytest
import torch

from hte_lab.model import MLPYieldModel
from hte_lab.onnx_export import (
    Parity,
    YieldPercent,
    check_parity,
    export_onnx,
    opset_version,
)
from hte_lab.pipeline import export_onnx as export_stage
from hte_lab.pipeline import prepare, train_mlp
from hte_lab.pipeline.config import (
    MLP_MODEL_PATH,
    MLP_ONNX_PATH,
    ONNX_PARITY_PATH,
    TEST_PATH,
    read_table,
)
from hte_lab.reagents import ROLES, ReagentCatalog
from hte_lab.serving import FEATURES_KEY, OnnxYieldModel


class Fixed:
    """A stand-in model that returns fixed predictions."""

    def __init__(self, values: list[float]) -> None:
        self.values = np.asarray(values, dtype=float)

    def predict(self, reactions: pd.DataFrame) -> np.ndarray:
        return self.values


@pytest.mark.unit
class TestPieces:
    def test_output_is_percent_clipped_to_0_100(self) -> None:
        module = YieldPercent(torch.nn.Identity())
        output = module(torch.tensor([[-0.2], [0.5], [1.3]]))
        assert output.flatten().tolist() == pytest.approx([0.0, 50.0, 100.0])

    def test_parity_within_tolerance(self) -> None:
        reactions = pd.DataFrame({"x": [1, 2, 3]})
        parity = check_parity(Fixed([1, 2, 3]), Fixed([1, 2.0005, 3]), reactions)
        assert parity.rows == 3
        assert parity.max_abs_diff == pytest.approx(0.0005)
        assert parity.passed

    def test_parity_beyond_tolerance(self) -> None:
        reactions = pd.DataFrame({"x": [1, 2, 3]})
        parity = check_parity(Fixed([1, 2, 3]), Fixed([1, 2, 3.5]), reactions)
        assert not parity.passed
        assert parity.to_dict()["passed"] is False


@pytest.fixture
def trained(project_dir: Path) -> Path:
    """The temporary project with prepared data and a trained MLP."""
    prepare.main()
    train_mlp.main()
    return project_dir


@pytest.fixture
def exported(trained: Path) -> tuple[MLPYieldModel, OnnxYieldModel]:
    catalog = ReagentCatalog.default()
    model = MLPYieldModel.load(MLP_MODEL_PATH, catalog)
    export_onnx(model, MLP_ONNX_PATH)
    return model, OnnxYieldModel(MLP_ONNX_PATH, catalog)


def held_out_reactions() -> pd.DataFrame:
    """The reagent columns of the prepared test set."""
    return read_table(TEST_PATH)[list(ROLES)]


@pytest.mark.integration
def test_onnx_gives_the_same_yields(exported: tuple) -> None:
    model, onnx_model = exported
    parity = check_parity(model, onnx_model, held_out_reactions())
    assert parity.passed, parity
    assert onnx_model.feature_names == model.encoder.feature_names


@pytest.mark.integration
def test_batch_axis_is_dynamic(exported: tuple) -> None:
    _, onnx_model = exported
    row = onnx_model.encoder.encode(held_out_reactions().head(1))
    single = onnx_model.predict_features(row)
    for size in (1, 8, 64):
        batch = onnx_model.predict_features(np.repeat(row, size, axis=0))
        assert batch.shape == (size,)
        assert np.allclose(batch, single[0], atol=1e-5)  # rows do not mix


@pytest.mark.integration
def test_graph_is_valid_and_records_its_inputs(exported: tuple) -> None:
    model, _ = exported
    graph = onnx.load(str(MLP_ONNX_PATH))
    onnx.checker.check_model(graph)
    metadata = {entry.key: entry.value for entry in graph.metadata_props}
    assert json.loads(metadata[FEATURES_KEY]) == model.encoder.feature_names
    assert [tensor.name for tensor in graph.graph.input] == ["features"]
    assert opset_version(MLP_ONNX_PATH) >= 17


@pytest.mark.integration
def test_catalog_mismatch_is_caught(exported: tuple, tmp_path: Path) -> None:
    model, _ = exported
    graph = onnx.load(str(MLP_ONNX_PATH))
    shuffled = list(reversed(model.encoder.feature_names))
    onnx.helper.set_model_props(graph, {FEATURES_KEY: json.dumps(shuffled)})
    onnx.save(graph, str(tmp_path / "shuffled.onnx"))
    with pytest.raises(ValueError, match="other reagents"):
        OnnxYieldModel(tmp_path / "shuffled.onnx", ReagentCatalog.default())

    del graph.metadata_props[:]
    onnx.save(graph, str(tmp_path / "bare.onnx"))
    with pytest.raises(ValueError, match="does not record"):
        OnnxYieldModel(tmp_path / "bare.onnx", ReagentCatalog.default())


@pytest.mark.integration
def test_serving_runs_without_torch(exported: tuple) -> None:
    code = (
        "import sys, numpy as np\n"
        "from hte_lab.reagents import ReagentCatalog\n"
        "from hte_lab.serving import OnnxYieldModel\n"
        "model = OnnxYieldModel('models/mlp.onnx', ReagentCatalog.default())\n"
        "print(model.predict_features(np.zeros((2, len(model.feature_names)))).shape)\n"
        "print('torch' in sys.modules)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=Path.cwd(), capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.split("\n")[:2] == ["(2,)", "False"]


@pytest.mark.integration
def test_export_stage_writes_graph_and_parity(
    trained: Path, capsys: pytest.CaptureFixture
) -> None:
    export_stage.main()
    report = json.loads(ONNX_PARITY_PATH.read_text(encoding="utf-8"))
    assert report["passed"] is True
    assert report["rows"] == len(held_out_reactions())
    assert MLP_ONNX_PATH.exists()
    assert "parity on" in capsys.readouterr().out


@pytest.mark.integration
def test_export_stage_fails_on_a_mismatch(
    trained: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    broken = Parity(rows=1, max_abs_diff=1.0, mean_abs_diff=1.0, atol=1e-3)
    monkeypatch.setattr(export_stage, "check_parity", lambda *args: broken)
    with pytest.raises(SystemExit, match="differ from PyTorch"):
        export_stage.main()
