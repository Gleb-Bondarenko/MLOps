"""Build a servable model from raw plates: prepare, train the MLP, export ONNX.

This is the job the training container runs. It is the part of dvc.yaml that
produces ``models/mlp.onnx``, without the baseline and without MLflow, so the
training image needs neither scikit-learn's ridge model nor a tracking store.
Paths are relative to the working directory, as in the pipeline.
"""

from hte_lab.pipeline import export_onnx, prepare, train_mlp


def main() -> None:
    prepare.main()
    train_mlp.main()
    export_onnx.main()


if __name__ == "__main__":
    main()
