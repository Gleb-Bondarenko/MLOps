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
├── dvc.yaml                # pipeline: prepare -> train -> evaluate
├── dvc.lock                # hashes of the last pipeline run
├── params.yaml             # pipeline parameters
├── src/hte_lab/            # project package
│   ├── cli.py              # command-line entry point
│   ├── metrics.py          # campaign metrics
│   ├── reagents.py         # reagent catalog: names and SMILES by role
│   ├── space.py            # reaction space: all reagent combinations
│   ├── pipeline/           # pipeline stages: prepare, train, evaluate
│   └── resources/
│       └── reagents.csv    # 45 reagents of the original screen
├── data/
│   ├── plates.dvc          # pointer to the raw plate files stored with DVC
│   └── prepared/           # train/test split (DVC) and data summary (Git)
├── models/                 # trained models (DVC)
├── metrics/                # model metrics (Git)
├── scripts/                # data download scripts
├── tests/                  # pytest test suite
└── reports/                # one report per homework
```

## Homework assignments

| # | Topic | Status | Report |
|---|---|---|---|
| 1 | Project setup: uv, Ruff, ty, pytest | Done | [reports/hw1.md](reports/hw1.md) |
| 2 | Git branching with Gitflow | Done | [reports/hw2.md](reports/hw2.md) |
| 3 | Data and pipeline versioning with DVC | Done | [reports/hw3.md](reports/hw3.md) |
| 4 | Testing the ML pipeline | Planned | — |
| 5 | Experiment tracking with MLflow | Planned | — |
| 6 | DVC experiments and profiling | Planned | — |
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
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run ty check
```

## Reproduce the pipeline

The data, prepared splits and trained model are stored in a private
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
