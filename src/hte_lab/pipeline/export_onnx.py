"""Stage: export the MLP to ONNX and check it against PyTorch on the test set.

The stage fails if any test reaction gets a yield that differs by more than
the tolerance, so a broken export can never reach the registry.
"""

import json

from hte_lab.model import MLPYieldModel
from hte_lab.onnx_export import check_parity, export_onnx, opset_version
from hte_lab.pipeline.config import (
    MLP_MODEL_PATH,
    MLP_ONNX_PATH,
    ONNX_PARITY_PATH,
    TEST_PATH,
    read_table,
)
from hte_lab.reagents import ROLES, ReagentCatalog
from hte_lab.serving import OnnxYieldModel


def main() -> None:
    catalog = ReagentCatalog.default()
    model = MLPYieldModel.load(MLP_MODEL_PATH, catalog)
    export_onnx(model, MLP_ONNX_PATH)

    test = read_table(TEST_PATH)[list(ROLES)]
    parity = check_parity(model, OnnxYieldModel(MLP_ONNX_PATH, catalog), test)
    report = {**parity.to_dict(), "opset": opset_version(MLP_ONNX_PATH)}
    ONNX_PARITY_PATH.parent.mkdir(parents=True, exist_ok=True)
    ONNX_PARITY_PATH.write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(
        f"Exported {MLP_ONNX_PATH} (opset {report['opset']}); parity on "
        f"{parity.rows} test reactions: max |diff| {parity.max_abs_diff:.2e}% "
        f"(tolerance {parity.atol:.0e}%)"
    )
    if not parity.passed:
        raise SystemExit("ONNX predictions differ from PyTorch beyond the tolerance")


if __name__ == "__main__":
    main()
