# HW5 — Experiment Tracking with MLflow

## Task

1. Record training runs in MLflow: parameters, metrics over epochs, final
   test metrics, tags that identify the code and data, and artifacts.
2. Run several experiments and compare them.

## Why track experiments

With two runs the results fit in one's head; with twenty, questions start:
which run used which network size, on which data, with which code. A
tracker answers them for every run, the way a lab notebook records the
conditions, reagent batches and results of every experiment.

## Design

**One run per evaluation.** The `evaluate` and `evaluate_mlp` stages compute
the test metrics and then record the run. Training code does not know about
MLflow: training and bookkeeping stay separate.

**No server needed.** Runs are written straight into a local SQLite file,
`mlflow.db`, so `dvc repro` works whether or not the MLflow server is
running; the server is only for browsing. The file and the artifact folder
`mlruns/` stay out of Git.

**Parameters come from the saved model**, not from `params.yaml`: the run
records exactly what the model was trained with.

**Runs follow DVC.** When DVC skips an unchanged stage, no run is recorded; a
new run appears only when a model is really re-trained or re-evaluated.

**Switches.** `HTE_LAB_RUN_NAME` labels a run, `HTE_LAB_TRACKING=off` turns
tracking off, and `MLFLOW_TRACKING_URI` points to another store.

**The author is git's `user.name`.** By default MLflow records the operating
system account name, which is wrong on a shared computer; git's name signs the
commits and is correct wherever git is set up.

## What a run records

| Kind | Examples |
|---|---|
| Parameters | `mlp.hidden_sizes = 128,64`, `mlp.dropout`, `mlp.learning_rate`, `prepare.test_size`, `data.train_reactions` |
| Metrics | `rmse`, `mae`, `r2`, `top_recall`; `train_loss` at every epoch |
| Tags | `model`, `git.commit`, `git.branch`, `git.dirty`, `data.plates.md5`, `data.train.md5`, `data.test.md5`, `mlflow.user` |
| Artifacts | the model file, metrics JSON, `params.yaml`, the training curve and a parity plot |

Parameters use the names from `params.yaml`; lists are joined into one
string, so they read as one cell in the comparison table. The data hashes are
the same MD5s that DVC records, so a run can be matched to `dvc.lock`.
`git.dirty = true` warns that the working tree had uncommitted changes, so the
code may differ from the recorded commit.

![Parity plot of the MLP](images/hw5_parity_mlp.png)

The parity plot puts predicted against measured yields; perfect predictions
lie on the diagonal. It shows what a single RMSE cannot: the error is spread
evenly over the whole yield range, with a few outliers.

## Experiments

Each experiment changes one MLP parameter from the defaults and tests one
hypothesis. All runs use the same data and split.

| Run | Change | RMSE, % | MAE, % | R² | Top-10% recall |
|---|---|---|---|---|---|
| `mlp` | — (defaults) | **5.09** | **3.60** | **0.966** | 0.892 |
| `mlp-no-dropout` | dropout 0.1 → 0 | 5.26 | 3.67 | 0.964 | 0.892 |
| `mlp-short-training` | 200 → 30 epochs | 6.29 | 4.46 | 0.948 | 0.855 |
| `mlp-fast-lr` | learning rate 0.001 → 0.01 | 6.82 | 4.94 | 0.939 | **0.916** |
| `mlp-small-net` | hidden layers 128, 64 → 16 | 8.23 | 5.85 | 0.911 | 0.843 |
| `baseline` | ridge regression | 14.91 | 11.99 | 0.707 | 0.651 |

![RMSE of all runs](images/hw5_rmse.png)

![Training loss of the MLP runs](images/hw5_train_loss.png)

The default configuration has the lowest errors, and every hypothesis held.
Comparing the training loss with the test error shows *why* a run is worse.
The loss is a mean squared error on yields as fractions, so its square root
is the training error in yield percent.

- **A small network underfits.** `mlp-small-net` levels off near a loss of
  0.008 — about 9% yield already on the training data. The error is high on
  both training and test data: 16 neurons cannot represent the reagent
  interactions. It is still far better than the additive baseline.
- **Without dropout the network leans towards overfitting.** `mlp-no-dropout`
  ends with a training loss four times lower than the default
  (0.00048 vs about 0.002) but a slightly higher test error (5.26 vs 5.09).
  The effect is small, from a single seed, and the logged loss of the default
  run is inflated by dropout itself, which is active during training. Dropout
  most likely helps a little; repeating the runs with several seeds, planned
  for HW6, would show whether the difference is real.
- **Thirty epochs are too few.** `mlp-short-training` stops before the loss
  reaches its plateau.
- **A tenfold learning rate makes training noisy.** The `mlp-fast-lr` curve
  oscillates and ends higher (0.006): steps that large overshoot the minimum.
  Its top-10% recall is the highest, but the top 10% of the test set is 83
  reactions, so the difference from the default, 0.916 vs 0.892, is two
  reactions — within the noise of a single run.

![Top-10% recall of all runs](images/hw5_top_recall.png)

The last point is a general one: RMSE averages over all 826 test reactions and
is the more reliable comparison, while top-10% recall depends on a few dozen
reactions and moves in steps of about 0.012.

## Problems met

- **A fixture pasted twice.** The second copy of the autouse fixture that
  turns tracking off was glued to the end of a line:
  `monkeypatch.setenv(...)@pytest.fixture(autouse=True)`. Python reads `@` in
  the middle of a line as matrix multiplication, so this is valid syntax; the
  decorator moved into that expression, and the second `def no_tracking`
  without a decorator replaced the fixture. Tests still passed, but every
  integration test recorded MLflow runs and the suite took 79 s instead of
  about 45 s. A warning from MLflow inside a test that should not use it gave
  the problem away; `ruff check` reports such a redefinition as F811.
- **The run author was the OS account.** On a shared computer MLflow recorded
  the Windows account name. Runs now take the author from git's `user.name`;
  existing runs were corrected with `MlflowClient().set_tag`.
- **Unformatted committed files.** Some test files and `config.py` had been
  committed without `ruff format`; a `style:` commit fixed them first. CI in
  Extra CI task will reject such changes automatically.
- **A deprecation warning from MLflow.** MLflow's SQLite store uses a
  SQLAlchemy feature deprecated in version 2.1. It comes from the library, not
  the project, and does not affect the results.
- **The new MLflow UI opens on GenAI tracing.** Training runs are on the
  experiment's **Runs** tab, not on the default overview page.
- **Printing the comparison page cut the table.** Wide tables scroll
  horizontally and lost two of five runs in a PDF. The numbers above were
  exported exactly with `mlflow.search_runs(...)`.

## How to reproduce

```bash
uv run dvc repro                     # records runs for changed models
uv run mlflow server --backend-store-uri sqlite:///mlflow.db --port 5000
```

One experiment, e.g. the small network (PowerShell):

```powershell
$env:HTE_LAB_RUN_NAME = "small-net"
# set mlp.hidden_sizes to [16] in params.yaml
uv run dvc repro
git restore params.yaml
```

All runs as a table:

```bash
uv run python -c "import mlflow; mlflow.set_tracking_uri('sqlite:///mlflow.db'); print(mlflow.search_runs(experiment_names=['hte-lab-yields'])[['tags.mlflow.runName', 'metrics.rmse', 'metrics.r2']])"
```