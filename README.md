# Virtual HTE Lab — MLOps Course Project

[![CI](https://github.com/Gleb-Bondarenko/MLOps/actions/workflows/ci.yml/badge.svg?branch=develop)](https://github.com/Gleb-Bondarenko/MLOps/actions/workflows/ci.yml)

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
a chosen version is promoted in the model registry. A prediction service in a
container answers yields for reactions given by reagent names; in Kubernetes
it runs as three replicas behind an API key, reads the model from a
persistent volume and takes new model versions without downtime. A planner
will use it to choose the next reactions. Dashed parts are planned for later
homework.

```mermaid
flowchart LR
    lab["Virtual HTE lab<br/>replays the original screen"] -->|"new plate of results"| data[("Versioned data<br/>DVC + Backblaze B2")]
    data --> pipeline["Training pipeline<br/>prepare → train → export → evaluate"]
    pipeline -->|"every evaluation"| mlflow[("MLflow tracking<br/>runs · metrics · ONNX models")]
    mlflow -->|"register · promote"| registry[("Model registry<br/>@champion · @challenger")]
    registry -->|"ONNX graph, mounted read-only"| service["Prediction service<br/>FastAPI · ONNX Runtime<br/>Docker · Kubernetes"]
    service -->|"predicted yields"| planner["Experiment planner"]
    planner -->|"next reactions to run"| lab
    classDef planned stroke-dasharray: 5 5
    class planner planned
```


### Data pipeline


Raw plates are downloaded from the original publication at a pinned commit and
versioned with DVC. The pipeline trains two models on the same split — an
additive ridge baseline and a neural network — exports the network to ONNX,
checks that the exported graph gives the same yields, and evaluates both
models on the same test set. Every stage reads its own section of
`params.yaml`; DVC re-runs only the stages whose code, data or parameters
changed.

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
    mlp --> export("export_onnx<br/>ONNX · parity check")
    export --> onnx["mlp.onnx"]
    baseline --> evaluate("evaluate")
    mlp --> evaluate_mlp("evaluate_mlp")
    onnx --> evaluate_mlp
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
(p = 0.005); see [HW6](reports/hw6.md). The ONNX export of the MLP agrees with
PyTorch to within 0.00002 points of yield on every test reaction; see
[HW7](reports/hw7.md).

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
├── .github/                # CI workflow, Dependabot, branch ruleset
├── dvc.yaml                # pipeline: prepare -> train / train_mlp -> export -> evaluate
├── dvc.lock                # hashes of the last pipeline run
├── params.yaml             # pipeline parameters
├── src/hte_lab/            # project package
│   ├── cli.py              # command-line entry point
│   ├── metrics.py          # campaign metrics
│   ├── reagents.py         # reagent catalog: names and SMILES by role
│   ├── space.py            # reaction space: all reagent combinations
│   ├── features.py         # one-hot encoding of reactions
│   ├── model.py            # PyTorch MLP: dataset, batches, network, training
│   ├── onnx_export.py      # ONNX export and parity check against PyTorch
│   ├── serving.py          # ONNX Runtime predictions without PyTorch
│   ├── service.py          # HTTP service: yields from reagent names (FastAPI)
│   ├── tracking.py         # MLflow runs: params, metrics, tags, ONNX model
│   ├── registry.py         # MLflow model registry: register, promote, load
│   ├── plots.py            # parity plot saved with every run
│   ├── compare.py          # seed-repeated comparisons from MLflow runs
│   ├── profiling.py        # torch.profiler report of the training loop
│   ├── debug.py            # short training run in anomaly mode
│   ├── pipeline/           # pipeline stages
│   └── resources/
│       └── reagents.csv    # 45 reagents of the original screen
├── compose.yaml            # the whole lab: MLflow server, training job, service
├── docker/                 # Dockerfiles: training job and prediction service
├── airflow/                # Airflow: the plate intake DAG and its compose file
├── charts/hte-lab/         # Helm chart: one set of templates, values per environment
├── k8s/                    # Kubernetes: cluster, Deployment, Services, rollout patch,
│                           #   settings per environment, model volume, quota, demos
├── data/
│   ├── plates.dvc          # pointer to the raw plate files stored with DVC
│   └── prepared/           # train/test split (DVC) and data summary (Git)
├── models/                 # trained models and the ONNX graph (DVC)
├── metrics/                # model metrics, training curve, ONNX parity (Git)
├── scripts/                # data download, rollout watcher, Kubernetes check, plate drop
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
| 7 | Model registry and ONNX export | Done | [reports/hw7.md](reports/hw7.md) |
| 8 | Docker | Done | [reports/hw8.md](reports/hw8.md) |
| 9 | Docker Compose | Done | [reports/hw9.md](reports/hw9.md) |
| 10 | Kubernetes | Done | [reports/hw10.md](reports/hw10.md) |
| 11 | ConfigMaps, Secrets and storage | Done | [reports/hw11.md](reports/hw11.md) |
| 12 | Kubernetes configuration check | Done | [reports/hw12.md](reports/hw12.md) |
| 13 | Continuous integration | Done | [reports/hw13.md](reports/hw13.md) |
| 14 | Helm | Done | [reports/hw14.md](reports/hw14.md) |
| 15 | Airflow | Done | [reports/hw15.md](reports/hw15.md) |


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
`mlflow.db`, so no server has to be running while the pipeline works. An MLP
run also logs the ONNX graph as an MLflow model, ready for the registry. To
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
setting and the paired differences with a t-test. Create an MLflow
experiment from the repository root before running experiments into it:
MLflow fixes where an experiment stores its files when it is created.

The profiler measures the pipeline's own training step and writes a trace and
CPU and memory tables to `profiling/`; the debug run trains briefly with
autograd's anomaly detection and can stop in the debugger:

```bash
uv run python -m hte_lab.profiling                 # batch size from params.yaml
uv run python -m hte_lab.profiling --batch-size 512 --output-dir profiling/batch512
uv run python -m hte_lab.debug --breakpoint        # PYTHONBREAKPOINT=0 skips the stop
```

## Model registry and ONNX

The `export_onnx` stage writes `models/mlp.onnx`: the network plus the step
to percent yield clipped to 0–100%, with a dynamic batch axis and the order
of the 45 reagent features in the file's metadata. The stage fails if any
test reaction's yield differs from PyTorch's by more than 0.001 points.
`hte_lab.serving` runs the graph with ONNX Runtime and never imports PyTorch.

Registered versions of the model live in the MLflow registry as
`hte-lab-yield-mlp`; the alias `champion` points at the version in use and
`challenger` at a candidate:

```bash
uv run python -m hte_lab.registry register --alias champion  # newest MLP run
uv run python -m hte_lab.registry register                   # a challenger
uv run python -m hte_lab.registry list
uv run python -m hte_lab.registry promote --version 2        # champion -> 2
uv run python -m hte_lab.registry promote --version 1        # roll back
uv run python -m hte_lab.registry predict --model champion   # without torch
```

Each version's description is generated from its source run: architecture,
test metrics, git commit and data hashes. A version left without aliases is
tagged `archived=true` and can be promoted again.

## Containers

Two images are built from the same `uv.lock`, each with only its dependency
group: the training job (PyTorch CPU, about 1.8 GB) and the prediction
service (FastAPI and ONNX Runtime, about 0.5 GB, no PyTorch). Build them from
the repository root:

```bash
docker build -f docker/train.Dockerfile -t hte-lab-train:0.12.0 .
docker build -f docker/serve.Dockerfile -t hte-lab-serve:0.12.0 .
```

The training job reads `params.yaml` and `data/plates` from a mounted folder
and writes the prepared data, the model and its ONNX graph back there:

```bash
mkdir -p train-run/data && cp params.yaml train-run/ && cp -r data/plates train-run/data/
docker run --rm -v "$PWD/train-run:/work" hte-lab-train:0.12.0
```

The service reads the ONNX graph from a read-only volume, so one image
serves any model version; without a graph it answers 503 and explains what
to mount. Interactive API docs are at <http://127.0.0.1:8000/docs>:

```bash
docker run -d --name hte-serve -p 8000:8000 -v "$PWD/models:/models:ro" hte-lab-serve:0.12.0
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" \
  -d '{"reactions": [{"aryl_halide": "1-iodo-4-methoxybenzene", "ligand": "AdBrettPhos",
       "base": "MTBD", "additive": "5-phenylisoxazole"}]}'
```

| Endpoint | Answer |
|---|---|
| `GET /health` | readiness: 200 with the model and its SHA-256, or 503 when no graph is mounted |
| `GET /live` | liveness: 200 whenever the process answers, model or not |
| `GET /reagents` | the accepted reagent names by role |
| `POST /predict` | yields in percent; 422 for an unknown reagent or a malformed request; 401 without the key when `HTE_LAB_API_KEY` is set; 413 above `HTE_LAB_MAX_REACTIONS` |

## The lab with Docker Compose

`compose.yaml` starts the whole lab on one machine: an MLflow server, the
training job and the prediction service, in order. The job waits for the
server to be healthy, logs its evaluation run and ONNX model to it at
`http://mlflow:5000` and leaves the graph in a shared volume; the service
starts once the job has finished and mounts that volume read-only.

```mermaid
flowchart LR
    mlflow["mlflow<br/>MLflow server :5000"]
    train["train<br/>prepare → train → export → evaluate"]
    serve["serve<br/>FastAPI :8000"]
    train -->|"runs, ONNX model"| mlflow
    train -->|"models volume"| serve
    mlflow -. "1. healthy" .-> train
    train -. "2. exit code 0" .-> serve
```

```bash
export GIT_COMMIT=$(git rev-parse HEAD)   # recorded in the images and the runs
docker compose build
docker compose up -d
docker compose ps -a                      # mlflow healthy, train Exited (0), serve healthy
docker compose run --rm train python -m hte_lab.registry register --alias champion
docker compose down                       # the volumes, and the server's data, stay
```

The MLflow UI is at <http://127.0.0.1:5000> and the service at
<http://127.0.0.1:8000/docs>; both ports are published on localhost only.

## Kubernetes

The service runs in a local [kind](https://kind.sigs.k8s.io/) cluster: one
control plane and three workers, Kubernetes 1.36 pinned by the node image's
digest, and two namespaces, `stage` and `production`. A Deployment keeps
three replicas, replaces any that fail and rolls out changes one replica at a
time without stopping a working one. What belongs to an environment is kept
out of the image:

| What | Where |
|---|---|
| model path, batch limit | ConfigMap `hte-lab-config`, one file per environment in `k8s/config/` |
| API key | Secret `hte-lab-api`, created with `kubectl`, never stored in Git |
| model versions | claim `hte-lab-models`, folders `v1/`, `v2/`; `subPath` picks one |
| CPU, memory, pods | ResourceQuota and LimitRange per namespace, `k8s/quota.yaml` |

```mermaid
flowchart LR
    client["Client<br/>127.0.0.1:30080<br/>X-API-Key"] --> svc["Service hte-lab-serve<br/>NodePort 30080"]
    svc --> pods["3 pods<br/>Deployment"]
    cm[("ConfigMap<br/>settings")] -. "envFrom" .-> pods
    secret[("Secret<br/>API key")] -. "secretKeyRef" .-> pods
    pvc[("PersistentVolumeClaim<br/>v1/ · v2/")] -. "/models, read-only" .-> pods
```

```bash
docker build -f docker/serve.Dockerfile -t hte-lab-serve:0.12.0 --build-arg GIT_COMMIT=$(git rev-parse HEAD) .
kind create cluster --config k8s/kind-config.yaml
kind load docker-image hte-lab-serve:0.12.0 --name hte-lab
kubectl apply -f k8s/namespaces.yaml
kubectl -n stage apply -f k8s/config/stage.yaml -f k8s/quota.yaml
export HTE_LAB_API_KEY=$(python -c "import secrets; print(secrets.token_urlsafe(24))")
kubectl -n stage create secret generic hte-lab-api --from-literal=api-key=$HTE_LAB_API_KEY
kubectl -n stage apply -f k8s/storage/models-pvc.yaml -f k8s/storage/models-loader.yaml
kubectl -n stage wait --for=condition=Ready pod/hte-lab-models-loader
kubectl -n stage exec hte-lab-models-loader -- mkdir -p /models/v1 /models/v2
kubectl cp models/mlp.onnx stage/hte-lab-models-loader:/models/v1/mlp.onnx
kubectl -n stage delete pod hte-lab-models-loader
kubectl -n stage apply -f k8s/deployment.yaml -f k8s/service.yaml
kubectl -n stage rollout status deployment/hte-lab-serve
curl http://127.0.0.1:30080/health
```

`/health` (readiness) keeps a replica out of the Service until it has a
model and valid settings; `/live` (liveness) restarts only a process that
stopped answering. To roll out another model, copy it into its own folder
of the volume and apply the patch that changes `subPath`, while
`scripts/watch_rollout.py` (which reads the key from `HTE_LAB_API_KEY`)
shows which model answers and whether any request fails:

```bash
uv run python scripts/watch_rollout.py --seconds 60   # in another terminal
kubectl -n stage patch deployment hte-lab-serve --patch-file k8s/rollout/model-v2.yaml
kubectl -n stage rollout history deployment/hte-lab-serve
kubectl -n stage rollout undo deployment/hte-lab-serve   # back to the previous revision
```

The volume of kind's default class is a folder on one node, so all replicas
run on that node. `k8s/demo/` holds two demonstrations: a container killed
for exceeding its memory limit, and data in a volume outliving its pod.
`kind delete cluster --name hte-lab` removes the cluster.

`scripts/check_k8s.py` checks the whole configuration automatically: it
deploys the service into a temporary namespace, checks the settings, the
key, the batch limit, a broken setting, the volume, the LimitRange and the
quota, writes the results to `reports/hw12_check.json` and deletes the
namespace.

```bash
uv run python scripts/check_k8s.py
```

## Helm

Stage and production are deployed from one chart, `charts/hte-lab/`; the
differences between them are in `values-stage.yaml` and
`values-production.yaml`. The plain manifests in `k8s/` stay for the
configuration check of HW12 and are kept equal to the chart by
`tests/test_helm.py`.

The chart does not create the API key or the model volume, so that
`helm uninstall` can never delete them. Before the first install into an
environment, create the Secret `hte-lab-api` (key `api-key`) and the claim
`hte-lab-models` with the model in folder `v1` (see the Kubernetes section).

```bash
helm upgrade --install hte-lab charts/hte-lab -n stage -f charts/hte-lab/values-stage.yaml
helm test hte-lab -n stage --logs
helm upgrade hte-lab charts/hte-lab -n stage -f charts/hte-lab/values-stage.yaml --set model.version=v2
helm history hte-lab -n stage
helm rollback hte-lab 1 -n stage
```

A change of settings restarts the pods by itself, and values that break
`values.schema.json` are refused before anything reaches the cluster.

## Airflow

The DAG `plate_intake` (`airflow/dags/plate_intake.py`) takes new plates
from the lab into a table of measured reactions. Every ten minutes a
FileSensor waits for `plate*.csv` in `airflow/lab/incoming/`; the run then
claims the files, checks every well against the reagent catalog, adds the
accepted reactions to `airflow/lab/reactions.csv` and archives the files with
a report in `airflow/lab/reports/`. The steps themselves are in
`src/hte_lab/intake.py` and can run twice without duplicating anything.

```bash
docker compose -f airflow/compose.yaml up -d     # http://localhost:8080
docker compose -f airflow/compose.yaml exec airflow airflow dags unpause plate_intake
uv run python scripts/drop_plate.py 1            # the robot drops plate 1
uv run python scripts/drop_plate.py 2 --spoil    # plate 2 with three bad wells
docker compose -f airflow/compose.yaml down
```

## Continuous integration

Every pull request and every push to `main` or `develop` runs
`.github/workflows/ci.yml` on GitHub Actions. Six jobs run in parallel:

| Job | Checks |
|---|---|
| Lint and lock file | `uv lock --check`, `ruff format --check`, `ruff check` |
| Types and tests | `ty check`, `pytest` with the coverage threshold |
| DVC pipeline is up to date | `dvc pull` with a read-only B2 key, then every stage against `dvc.lock` |
| Service image | build `docker/serve.Dockerfile`, check uid 1000, no PyTorch, `/live` and `/health` |
| Helm chart | `helm lint --strict` with each environment's values, `tests/test_helm.py` against the manifests in `k8s/` |
| Airflow DAG | installs Airflow with its constraints apart from the project; `tests/test_dag.py` loads the DAG |

The DVC job needs two repository secrets, a B2 application key limited to
reading the project's bucket:

```bash
gh secret set B2_KEY_ID
gh secret set B2_APPLICATION_KEY
```

A ruleset, kept in `.github/rulesets/main-and-develop.json`, protects `main`
and `develop`: changes arrive only through pull requests whose six checks
pass, and the branches cannot be deleted or force-pushed.

```bash
gh api -X POST repos/Gleb-Bondarenko/MLOps/rulesets --input .github/rulesets/main-and-develop.json
gh pr checks --watch        # follow the checks of the current branch's pull request
gh run view --log-failed    # the log of the steps that failed
```

Dependabot opens a pull request into `develop` when an action used in the
workflow has a new release.