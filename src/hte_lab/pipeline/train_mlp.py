"""Stage: train the neural-network yield model.

Saves the model and its training curve (mean loss per epoch), which DVC
shows as a plot.
"""

from hte_lab.model import MLPYieldModel, TrainConfig
from hte_lab.pipeline.config import (
    MLP_HISTORY_PATH,
    MLP_MODEL_PATH,
    TRAIN_PATH,
    load_params,
    read_table,
)
from hte_lab.reagents import ReagentCatalog


def main() -> None:
    config = TrainConfig.from_params(load_params("mlp"))
    train = read_table(TRAIN_PATH)

    model, history = MLPYieldModel.fit(train, config, ReagentCatalog.default())
    model.save(MLP_MODEL_PATH)

    MLP_HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    rows = ["epoch,loss"] + [f"{i},{loss:.6f}" for i, loss in enumerate(history, 1)]
    MLP_HISTORY_PATH.write_text("\n".join(rows) + "\n", encoding="utf-8", newline="\n")
    print(
        f"Trained on {len(train)} reactions for {config.epochs} epochs, "
        f"final loss {history[-1]:.5f} -> {MLP_MODEL_PATH}"
    )


if __name__ == "__main__":
    main()
