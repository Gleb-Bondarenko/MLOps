# Virtual HTE Lab — MLOps Course Project

**Student:** Gleb Bondarenko

A virtual self-driving lab for palladium-catalysed Buchwald–Hartwig C–N
cross-coupling. A model trained on high-throughput experimentation (HTE) data
predicts reaction yields and proposes which experiments to run next; each
round of "experiments" adds a new version of the data, and the model is
retrained, tracked and promoted through a reproducible MLOps pipeline.

The chemistry is deliberately simple: the point of the repository is the
engineering around the model — environment management, data versioning,
experiment tracking, model registry, containers, Kubernetes and CI.

## How it works

The lab runs as a loop. A virtual HTE lab replays the original screen one
plate at a time; every new plate becomes a new version of the data, the
pipeline retrains the yield model and records every evaluation in MLflow, and
a planner will use the model's predictions to choose the next reactions.
Dashed parts are planned for later homework.

```mermaid
flowchart LR
    lab["Virtual HTE lab<br/>replays the original screen"] -->|"new plate of results"| data[("Versioned data<br/>DVC + Backblaze B2")]
    data --> pipeline["Training pipeline<br/>prepare → train → evaluate"]
    pipeline -->|"every evaluation"| mlflow[("MLflow<br/>runs · metrics · artifacts")]
    pipeline --> model["Yield model"]
    model -->|"predicted yields"| planner["Experiment planner"]
    planner -->|"next reactions to run"| lab
    classDef planned stroke-dasharray: 5 5
    class planner planned
```

### Data pipeline

Raw plates are downloaded from the original publication at a pinned commit and
versioned with DVC. The pipeline trains two models on the same split — an
additive ridge baseline and a neural network — and evaluates both on the same
test set. Every stage reads its own section of `params.yaml`; DVC re-runs only
the stages whose code, data or parameters changed.

```mermaid
flowchart LR
    src["doylelab/rxnpredict<br/>pinned commit"] -->|"fetch_plates.py"| plates["data/plates/<br/>plate1–3.csv"]
    plates --> prepare("prepare<br/>clean · index · split")
    catalog["Reagent catalog<br/>45 reagents"] --> prepare
    prepare --> splits["train.csv<br/>test.csv"]
    splits --> train("train<br/>ridge baseline")
    splits --> train_mlp("train_mlp<br/>PyTorch MLP")
    train --> baseline["baseline.joblib"]
    train_mlp --> mlp["mlp.pt"]
    baseline --> evaluate("evaluate")
    mlp --> evaluate_mlp("evaluate_mlp")
    evaluate --> m1["metrics/<br/>baseline.json"]
    evaluate_mlp --> m2["metrics/<br/>mlp.json"]
```

### Model input

Each reaction is described by its four reagents, encoded as 45 binary
features, one per reagent. The baseline gives every reagent a fixed
contribution to the yield; the neural network's hidden layers also learn
interactions, such as a ligand that works well only with aryl iodides.

```mermaid
flowchart LR
    r["One reaction<br/>aryl halide · ligand · base · additive"] --> oh["One-hot encoding<br/>45 binary features"]
    oh --> ridge["Ridge baseline<br/>one weight per reagent"]
    oh --> mlp["MLP 45 → 128 → 64 → 1<br/>learns reagent interactions"]
    ridge --> y["Predicted yield, %"]
    mlp --> y
```

## Current results

All three plates, random 80/20 split (3,306 train / 826 test reactions):

| Model | RMSE, % | MAE, % | R² | Top-10% recall |
|---|---|---|---|---|
| Ridge baseline | 14.91 | 11.99 | 0.707 | 0.651 |
| MLP (PyTorch) | **5.09** | **3.60** | **0.966** | **0.892** |

Top-10% recall: if only the test reactions the model ranks in its top 10%
were run, the share of the truly best 10% that would be found.

Repeated over five seeds, the MLP's dropout of 0.1 lowers the test RMSE by
0.44 points compared with no dropout, in every one of the five seed pairs
(p = 0.005); see [HW6](reports/hw6.md).

## Data


The project uses the Buchwald–Hartwig HTE dataset of Ahneman et al.,
*Science* **2018**, 360, 186–190 (DOI: 10.1126/science.aar5169), published in
the [doylelab/rxnpredict](https://github.com/doylelab/rxnpredict) repository
under the MIT license. It contains 4,599 reactions run on three 1536-well
plates: 15 aryl halides × 4 ligands × 3 bases × 23 isoxazole additives, each
with a measured yield.

## Repository structure

```text
MLOps/
├── README.md
├── pyproject.toml          # project metadata, dependencies, tool settings
├── uv.lock                 # pinned dependency versions
├── .python-version         # Python version used by uv
├── .dvc/config             # DVC settings: Backblaze B2 remote
├── dvc.yaml                # pipeline: prepare -> train / train_mlp -> evaluate
├── dvc.lock                # hashes of the last pipeline run
├── params.yaml             # pipeline parameters
├── src/hte_lab/            # project package
│   ├── cli.py              # command-line entry point
│   ├── metrics.py          # campaign metrics
│   ├── reagents.py         # reagent catalog: names and SMILES by role
│   ├── space.py            # reaction space: all reagent combinations
│   ├── features.py         # one-hot encoding of reactions
│   ├── model.py            # PyTorch MLP: dataset, batches, network, training
│   ├── tracking.py         # MLflow runs: params, metrics, tags, artifacts
│   ├── plots.py            # parity plot saved with every run
│   ├── compare.py          # seed-repeated comparisons from MLflow runs
│   ├── profiling.py        # torch.profiler report of the training loop
│   ├── debug.py            # short training run in anomaly mode
│   ├── pipeline/           # pipeline stages
│   └── resources/
│       └── reagents.csv    # 45 reagents of the original screen
├── data/
│   ├── plates.dvc          # pointer to the raw plate files stored with DVC
│   └── prepared/           # train/test split (DVC) and data summary (Git)
├── models/                 # trained models (DVC)
├── metrics/                # model metrics and training curve (Git)
├── scripts/                # data download scripts
├── tests/                  # unit, integration and e2e tests
└── reports/                # one report per homework
```

## Homework assignments

| # | Topic | Status | Report |
|---|---|---|---|
| 1 | Project setup: uv, Ruff, ty, pytest | Done | [reports/hw1.md](reports/hw1.md) |
| 2 | Git branching with Gitflow | Done | [reports/hw2.md](reports/hw2.md) |
| 3 | Data and pipeline versioning with DVC | Done | [reports/hw3.md](reports/hw3.md) |
| 4 | Testing the ML pipeline | Done | [reports/hw4.md](reports/hw4.md) |
| 5 | Experiment tracking with MLflow | Done | [reports/hw5.md](reports/hw5.md) |
| 6 | DVC experiments and profiling | Done | [reports/hw6.md](reports/hw6.md) |
| 7 | Model registry and ONNX export | Planned | — |
| 8 | Docker | Planned | — |
| 9 | Docker Compose | Planned | — |
| 10 | Kubernetes | Planned | — |
| 11 | ConfigMaps, Secrets and storage | Planned | — |
| 12 | Continuous integration | Planned | — |

## Quick start

Requires [uv](https://docs.astral.sh/uv/). It installs the right Python
version and all dependencies from `uv.lock`.

```bash
uv sync
uv run hte-lab
uv run ruff check .
uv run ruff format --check .
uv run ty check
```

Tests are marked by level; the full run also measures coverage and fails
below 85%:

```bash
uv run pytest                          # all tests with coverage
uv run pytest -m unit --no-cov         # one function or class at a time
uv run pytest -m integration --no-cov  # pipeline stages on files
uv run pytest -m e2e --no-cov          # the whole dvc.yaml pipeline
```

## Reproduce the pipeline

The data, prepared splits and trained models are stored in a private
Backblaze B2 bucket. With access keys, pull them from the DVC remote:

```bash
uv run dvc pull
```

Without access, rebuild everything from the public source. The download is
pinned to one commit, so the files are byte-for-byte identical to the
versioned ones and DVC recognises them by hash:


```bash
uv run python scripts/fetch_plates.py --plates 1 2 3
uv run dvc repro
uv run dvc metrics show
```

## Experiment tracking

Every evaluation stage records an MLflow run in a local SQLite database,
`mlflow.db`, so no server has to be running while the pipeline works. To
browse and compare runs, start the MLflow UI and open
<http://127.0.0.1:5000>:

```bash
uv run mlflow server --backend-store-uri sqlite:///mlflow.db --port 5000
```

Environment variables control tracking:

| Variable | Effect |
|---|---|
| `HTE_LAB_RUN_NAME=wide-net` | adds a label to the run name, e.g. `mlp-wide-net` |
| `HTE_LAB_TRACKING=off` | disables tracking |
| `MLFLOW_TRACKING_URI` | stores runs elsewhere, e.g. on a shared MLflow server |
| `MLFLOW_EXPERIMENT_NAME` | collects runs in another MLflow experiment, e.g. one study |

Inside `dvc exp run` a run is named after its DVC experiment, e.g.
`mlp-brisk-ryas`, and tagged `dvc.experiment`.

## Experiments and profiling

`dvc exp run` tries other parameters without editing `params.yaml`; with
`--temp` each experiment runs in a temporary copy of the repository, and DVC
keeps its results for `dvc exp show`. An experiment changes only parameters,
so it can reuse the main environment instead of building one per copy:

```bash
export MLFLOW_TRACKING_URI="sqlite:///$PWD/mlflow.db"
export MLFLOW_EXPERIMENT_NAME=dropout-seeds
export UV_PROJECT_ENVIRONMENT="$PWD/.venv" UV_NO_SYNC=1
for seed in 1 2 3 4 5; do
  for dropout in 0.0 0.1; do
    uv run dvc exp run --temp -S mlp.seed=$seed -S mlp.dropout=$dropout
  done
done
uv run dvc exp show --only-changed
uv run python -m hte_lab.compare --factor mlp.dropout
```

`compare` pairs the runs by seed and prints mean ± standard deviation per
setting and the paired differences with a t-test.

The profiler measures the pipeline's own training step and writes a trace and
CPU and memory tables to `profiling/`; the debug run trains briefly with
autograd's anomaly detection and can stop in the debugger:

```bash
uv run python -m hte_lab.profiling                 # batch size from params.yaml
uv run python -m hte_lab.profiling --batch-size 512 --output-dir profiling/batch512
uv run python -m hte_lab.debug --breakpoint        # PYTHONBREAKPOINT=0 skips the stop
```
