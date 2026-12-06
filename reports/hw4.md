# HW4 — Testing the ML Pipeline

## Task

1. Write tests for the whole pipeline: building blocks, model, data loader
   and training.
2. Make the functions full implementations, so there is something real to
   test.
3. Run the tests on every level.

## What was built

The pipeline gained a second model, a neural network written in PyTorch, next
to the ridge baseline from HW3.

| Component | File | What it does |
|---|---|---|
| `ReagentEncoder` | `features.py` | one-hot encoding of the four reagents: 45 features in catalog order; fails on an unknown reagent instead of silently writing zeros |
| `TrainConfig` | `model.py` | architecture and training settings from `params.yaml`, validated when created |
| `ReactionDataset` | `model.py` | PyTorch `Dataset` of (features, yield as a fraction) pairs |
| `DataLoader` | `model.py` | shuffled batches of 64, seeded |
| `YieldMLP` | `model.py` | 45 → 128 → 64 → 1 with ReLU and dropout |
| `train_network` | `model.py` | Adam on mean squared error; every random generator seeded, so the same seed gives the same model |
| `MLPYieldModel` | `model.py` | network plus encoder; saved with its config and feature names, which are checked against the catalog on load |

Two new DVC stages train and evaluate the network. `train_mlp` also writes the
training curve, declared as a DVC plot. One `evaluate` module serves both
models (`evaluate baseline`, `evaluate mlp`), because both expose the same
`predict(table)` interface.

All pipeline tables are read through one function, `read_table`. Since
pandas 3.1 the CSV parser reads every number to exactly the float it was
written from; `pyproject.toml` requires pandas >= 3.1, and a test guards this
behaviour.

## Tests

### Levels

| Level | Files | Tests | Time | What they check |
|---|---|---|---|---|
| unit | `test_metrics`, `test_reagents`, `test_space`, `test_features`, `test_model`, `test_config`, `test_prepare`, `test_baseline`, `test_cli` | 89 | 10.5 s | one function or class at a time |
| integration | `test_stages` | 8 | 7.6 s | each pipeline stage on files in a temporary project |
| e2e | `test_e2e` | 1 | 22.1 s | the real `dvc.yaml`, stage by stage, from raw plates to metrics |

The numbers follow the test pyramid: many fast unit tests, a few integration
tests and one slow end-to-end test. The single e2e test takes longer than all
89 unit tests together, because it starts five separate processes and each
loads PyTorch.

### Notable tests

- **The network learns.** On toy data where the yield depends on two of ten
  features, training reduces the loss more than fivefold and the mean error
  falls below 3% yield.
- **Training is reproducible.** The same seed gives identical predictions; a
  different seed gives different ones.
- **Saving keeps the model.** A saved and reloaded model predicts exactly the
  same values, and loading against a different reagent catalog is refused.
- **Predictions stay physical.** Outputs are clipped to 0–100%.
- **Data preparation is reproducible byte for byte**, and decimal yields such
  as `10.65781182` reach `train.csv` unchanged.
- **The e2e test reads the stage commands from `dvc.yaml`** and checks that
  every declared output appears, so a broken command or a renamed module
  fails the test.

### pytest features used

- **Fixtures in `conftest.py`.** `project_dir` builds a small project in a
  temporary folder — `params.yaml` with fast settings and two synthetic
  plates — and switches the working directory to it, because stages use paths
  relative to the project root, as DVC runs them.
- **Synthetic data with a known rule.** The yield is a sum of ligand and base
  effects plus a bonus for one ligand with aryl iodides — an interaction the
  additive baseline cannot learn.
- **Markers** `unit`, `integration` and `e2e`, registered in `pyproject.toml`
  and enforced with `--strict-markers`.
- **`parametrize`** for invalid configurations and edge cases.
- **`tmp_path`, `monkeypatch` and `capsys`** for temporary files, the working
  directory and printed output.

## Coverage

`pytest-cov` runs with every `uv run pytest` and fails the run below 85%. The
`if __name__ == "__main__":` guards are excluded, since tests call `main()`
directly.

```text
Name                                Stmts   Miss  Cover
-------------------------------------------------------
src\hte_lab\__init__.py                 0      0   100%
src\hte_lab\cli.py                      7      0   100%
src\hte_lab\features.py                25      0   100%
src\hte_lab\metrics.py                 18      0   100%
src\hte_lab\model.py                  116      0   100%
src\hte_lab\pipeline\config.py         21      0   100%
src\hte_lab\pipeline\evaluate.py       37      0   100%
src\hte_lab\pipeline\prepare.py        42      0   100%
src\hte_lab\pipeline\train.py          18      0   100%
src\hte_lab\pipeline\train_mlp.py      12      0   100%
src\hte_lab\reagents.py                53      0   100%
src\hte_lab\space.py                   35      0   100%
-------------------------------------------------------
TOTAL                                 384      0   100%
Required test coverage of 85% reached. Total coverage: 100.00%
```

Coverage shows that every line ran in some test, not that it is correct.
That is why the tests above check concrete results rather than only calling
the code.

## Results

All three plates, random 80/20 split (3,306 train / 826 test reactions):

| Model | RMSE, % | MAE, % | R² | Top-10% recall |
|---|---|---|---|---|
| Ridge baseline | 14.91 | 11.99 | 0.707 | 0.651 |
| MLP (PyTorch) | 5.09 | 3.60 | 0.966 | 0.892 |

The network cuts the error about threefold. The difference is the effect of
reagent interactions, which the additive baseline cannot represent. For the
virtual lab the top-10% recall matters most: running only the model's top
10% of reactions would find 89% of the truly best ones, against 65% with the
baseline.

![Training loss of the MLP](images/hw4_mlp_training_loss.png)

The loss drops sharply over the first ten epochs and levels off near 0.002.
The loss is a mean squared error on yields as fractions, so √0.002 ≈ 0.045,
about 4.5% yield on the training data, close to the 5.1% RMSE on the test
set: the network learned the pattern rather than memorising the training
reactions.

## Problems met

- **A duplicated TOML table.** The new `[tool.pytest.ini_options]` was added
  next to the old one instead of replacing it; TOML allows each table once, so
  `pyproject.toml` could not be read until the old table was removed.
- **Unmarked tests.** `pytest -m unit` first collected 32 tests instead of 89:
  the existing test files had no level marker. The count check found it; a
  module-level `pytestmark` fixed it.
- **A deprecated argument.** Reading CSVs with `float_precision="round_trip"`
  raised a `Pandas4Warning`: pandas 3.1 deprecated the argument, as its parser
  is now exact in every mode. The argument was removed; the test of exact
  parsing stays as a guard.
- **Formatting after copy-paste.** Some files lost their final newline and
  had a blank line inside the import block. `ruff format` and
  `ruff check --fix` fixed them, committed separately as `style:` so the
  history shows the commit changes no behaviour.

## How to run

```bash
uv run pytest                          # all 98 tests with coverage
uv run pytest -m unit --no-cov
uv run pytest -m integration --no-cov
uv run pytest -m e2e --no-cov
uv run pytest --cov-report=html        # coverage report in htmlcov/
uv run dvc repro
uv run dvc metrics show
uv run dvc plots show                  # training curve in dvc_plots/
```