# HW9 — Docker Compose

## Task

Describe the project's containers as one system in a Compose file and start
it with one command: services, their images, network, volumes and the order
in which they start.

## From separate containers to one system

In HW8 every container was started by hand with a long `docker run`: ports,
volumes and names on the command line, and the order kept in mind. Compose
describes the whole system in `compose.yaml` and starts it with
`docker compose up`. Here the system is the whole lab on one machine:

```mermaid
flowchart LR
    mlflow["mlflow<br/>MLflow server :5000"]
    train["train<br/>prepare → train → export → evaluate"]
    serve["serve<br/>FastAPI :8000"]
    train -->|"runs, ONNX model<br/>http://mlflow:5000"| mlflow
    train -->|"models volume"| serve
    mlflow -. "1. healthy" .-> train
    train -. "2. exit code 0" .-> serve
```

| Service | Image | Role |
|---|---|---|
| `mlflow` | official `ghcr.io/mlflow/mlflow:v3.18.0` | tracking server and model registry |
| `train` | `hte-lab-train:0.10.0` | job: trains, exports ONNX, logs the evaluation run and the model |
| `serve` | `hte-lab-serve:0.10.0` | prediction service, reads the ONNX graph from a shared volume |

## Design

### A real MLflow server

Until now MLflow was a SQLite file next to the code. The `mlflow` service is
a server of the same version as the client, with its database and artifacts
in the named volume `mlflow-data`. With `--artifacts-destination` the server
receives and serves artifact files itself, so clients need no shared folder:
everything goes over HTTP. This also removes the HW7 problem of an
experiment remembering a local file path. `--allowed-hosts` is MLflow 3's
protection against DNS rebinding: the server answers only requests addressed
to the names listed, including `mlflow:5000`, the name the training job uses.

### Order: healthy, then finished

`depends_on` expresses two kinds of dependency:

- `train` waits for `mlflow` to be **healthy** — its healthcheck polls
  `/health` — not merely started;
- `serve` waits for `train` to **complete successfully** (exit code 0), so
  the service starts only when there is a model to serve.

### Network and volumes

Compose puts the services on one network with its own DNS, so they find
each other by name: the training job logs to `http://mlflow:5000`. Three
named volumes outlive the containers:

| Volume | Holds | Mounted by |
|---|---|---|
| `mlflow-data` | the server's database and artifacts | `mlflow` |
| `train-work` | prepared data and metrics | `train` |
| `models` | `mlp.pt` and `mlp.onnx` | `train` (read-write), `serve` (read-only) |


`params.yaml` and the raw plates are bind-mounted from the project
read-only. Ports are published on `127.0.0.1` only: the MLflow UI and the
service are reachable from this computer, not from the local network.

### What the images needed

- **The training image gained the `analysis` group** (MLflow, scikit-learn),
  because the job now also evaluates the model and logs the run.
- **Writable folders for a non-root user.** Docker creates a named volume
  owned by root, and the job runs as `app` (uid 1000). The image now creates
  `/work/models` and its siblings owned by `app`; when an empty named volume
  is first mounted, Docker copies the folder's contents and owner into it.
- **The commit inside a container.** A container has neither git nor the
  repository, so runs would record `git.commit = unknown`. The commit is now
  a build argument: the image records it in the standard label
  `org.opencontainers.image.revision`, and in `HTE_LAB_GIT_COMMIT`, which
  tracking falls back to when git is missing. The `ARG` comes last in the
  Dockerfile, so a new commit rebuilds only the metadata, not the packages.

### Tests without Docker

`tests/test_compose.py` reads `compose.yaml` as YAML and checks what is easy
to break unnoticed: the Dockerfiles exist, the start order, the training job
logs to the server, the service mounts the model read-only and ports stay on
localhost. Removing `:ro` or a condition fails a test.

## Results

```text
$ docker compose up -d
 ✔️ Container hte-lab-mlflow-1  Healthy    19.6s
 ✔️ Container hte-lab-train-1   Exited     55.3s
 ✔️ Container hte-lab-serve-1   Started    55.4s
$ docker compose ps -a
hte-lab-mlflow-1   ...   Up (healthy)   127.0.0.1:5000->5000/tcp
hte-lab-serve-1    ...   Up (healthy)   127.0.0.1:8000->8000/tcp
hte-lab-train-1    ...   Exited (0)
```

The job trained the model, exported it, checked parity and logged the run
`mlp-compose` with its ONNX model to the server:

![The run mlp-compose on the MLflow server](images/hw9_mlflow.png)

The run carries the commit the image was built from
(`git.commit: 7b89438…`, the same as the image label) and, without git in
the container, the operating-system user `app` as its author.

```text
$ docker compose exec serve python -c "...urlopen('http://mlflow:5000/health')..."
b'OK'
$ docker compose run --rm train python -m hte_lab.registry register --alias champion
registered version 1 (run 5a5b826dc9af4bdfaac4d82d2e63f96c)
alias: champion -> 1
$ docker compose run --rm train python -m hte_lab.registry predict --model champion --rows 3
  measured   7.53%   predicted   5.00%
  ...
torch imported in this process: False
```

`predict` downloaded the ONNX graph from the server over HTTP.
`docker compose down` removed the containers and the network but not the
volumes; after `docker compose up -d` the registry still held version 1.

### The container is a reproducible environment

The model trained by Compose predicted 53.144% for the iodide reaction, with
a final training loss of 0.00183 — exactly the numbers of the model trained
in a container in HW8, although the image has since gained MLflow and
scikit-learn. On the same system with the same PyTorch, training is
reproducible bit for bit; the model trained on Windows differs (53.99%, test
RMSE 5.09 against 5.17), as HW8 found. The container is therefore the place
to train the reference model.

## Problems met


- **GitPython warnings.** MLflow tries to read the commit itself through
  GitPython and prints a long warning when git is missing; the training
  image sets `GIT_PYTHON_REFRESH=quiet`, since the commit is passed in
  explicitly.
- **A test overwritten by a paste.** The new tracking test replaced
  `test_git_tags_in_this_repository` instead of being added after it, and
  the suite still passed: 182 tests instead of the expected 183 gave it away.
  `git diff` showed the removed lines; the file was restored and the test
  added again. Counting tests is a cheap check that a change only adds.
- **Lint errors hidden by test output.** An earlier commit carried unsorted
  imports: `ruff check` failed, but the error scrolled away under the test
  run of the same command block. CI in HW12 will block such a commit.

## How to reproduce

```bash
export GIT_COMMIT=$(git rev-parse HEAD)
docker compose build
docker compose up -d
docker compose ps -a
docker compose logs train
docker compose run --rm train python -m hte_lab.registry register --alias champion
docker compose down
```
