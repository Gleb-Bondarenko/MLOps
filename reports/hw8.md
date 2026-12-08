# HW8 — Docker

## Task

Package the project into containers: an image that trains the model and an
image that serves predictions, built reproducibly, small, safe to run, with
the model kept out of the image.

## Why containers

`torch` and `onnxruntime` are not pure Python: their wheels hold compiled
libraries built for a particular operating system. A container packs the
application together with its environment — operating system, Python and
libraries — so an image that runs on this laptop runs the same way on a
server, in CI and in Kubernetes.

## Two images

| Image | Contents | Disk | Compressed | Role |
|---|---|---|---|---|
| `hte-lab-serve:0.9.0` | FastAPI, uvicorn, ONNX Runtime, pandas, the package | **519 MB** | **123 MB** | service, runs until stopped |
| `hte-lab-train:0.9.0` | PyTorch (CPU), ONNX, ONNX Script, pandas, the package | 1.78 GB | 388 MB | job, runs and exits |

The service is 3.4 times smaller; the difference is PyTorch, which a service
does not need since HW7 exported the model to ONNX. The two images also live
differently: a job ends with exit code 0, a service runs until stopped and
scales by the number of copies, not runs.

### One lock file, three dependency groups

`pyproject.toml` now splits the dependencies:

| Group | Packages | Used by |
|---|---|---|
| core (`dependencies`) | ONNX Runtime, pandas, NumPy, PyYAML | everything, including the service |
| `train` | PyTorch, ONNX, ONNX Script | training image |
| `analysis` | scikit-learn, MLflow, matplotlib, SciPy | baseline, evaluation, tracking |
| `serve` | FastAPI, uvicorn | service image |
| `dev` | pytest, Ruff, ty, DVC, httpx | development |

Locally `uv sync` installs every group (`default-groups`); an image installs
the core and its own group with `uv sync --locked --no-default-groups --group
serve`. Both images are built from the same `uv.lock`, so a container gets
exactly the package versions tested on the laptop.

## Inside the Dockerfiles


- **Base `python:3.13-slim`**, the Python version of `.python-version`. The
  full image adds about 1 GB of compilers the project does not use; `alpine`
  is smaller but uses the musl C library, for which `numpy` and
  `onnxruntime` publish no wheels, so they would be built from source.
- **uv from Astral's image**, the same version line as on the laptop
  (`0.13`), copied in with `COPY --from`.
- **Multi-stage build.** The first stage installs the packages into
  `/opt/venv`; the second starts from a clean `slim` and copies only that
  environment. uv, its cache and build leftovers stay out of the image.
- **Dependencies before code.** The lock file is copied and installed first,
  the source after it. Docker caches each layer, so a code change rebuilds
  only the last small layer: an unchanged rebuild of the service took 2.9 s,
  every step `CACHED`, against 16 s for installing the packages.
- **`--no-editable`** installs the package as a regular one, not a link to
  the source, so the second stage needs no `src/`.
- **A non-root user**, `app` with uid 1000: a compromised service gets no
  administrator rights inside the container.
- **`HEALTHCHECK`** polls `/health` every 30 s with Python's own `urllib`
  (slim images have no `curl`); `docker ps` shows `healthy`.
- **Exec-form `CMD`**, a JSON list: uvicorn runs without a shell in between,
  so the stop signal of `docker stop` reaches it.
- **`.dockerignore` allows, rather than denies**: it excludes everything and
  lets back in only `pyproject.toml`, `uv.lock`, `.python-version`,
  `README.md` and `src/`. The build context was 841 KB; without the file it
  would include the Windows `.venv`, the data, `mlflow.db` and `.git`, and a
  new stray file could never reach an image unnoticed.

## The model is not baked into the image

The service reads `/models/mlp.onnx` from a volume mounted read-only. One
image then serves any version the registry promotes, and a new model needs
no rebuild. Opening a graph costs far more than a prediction, so the service
opens it once and reuses it; only successful loads are kept, so a graph
mounted after start-up is picked up by the next request. Without a graph the
service stays up and answers 503 with what to mount — the "not ready yet"
state an orchestrator expects, not a crash loop.

## The API

Reactions are given by reagent names, as a chemist would write them; the
service encodes them with the catalog and the feature order stored in the
ONNX file. Names match regardless of case and spacing.

![Swagger UI of the service](images/hw8_docs.png)

FastAPI builds the interactive documentation at `/docs` from the request and
response models; the example request comes from the models themselves.

```text
GET  /health   -> {'status': 'ok', 'model_path': '/models/mlp.onnx',
                   'n_features': 45, 'providers': ['CPUExecutionProvider']}
POST /predict  aryl iodide vs aryl chloride, otherwise the same conditions
               -> 200 {'yields': [53.9911, 2.6253], 'n_reactions': 2}
POST /predict  ligand 'XPhoz'
               -> 422 {'detail': "unknown ligand: 'XPhoz'; GET /reagents
                   lists the accepted names"}
GET  /health   without a mounted graph
               -> 503 {'status': 'unavailable', ..., 'error': 'No ONNX graph
                   at /models/mlp.onnx. Mount the models folder read-only,
                   e.g. -v <project>/models:/models:ro, or set
                   HTE_LAB_MODEL_PATH.'}
```

The iodide against the chloride, with the same ligand, base and additive,
is a chemically sound answer: the C–Cl bond is stronger, oxidative addition
of aryl chlorides to Pd(0) is much slower, and the chlorides gave low yields
in the original screen too.

## Checks in the container

```text
$ docker exec hte-serve python -c "import torch"
ModuleNotFoundError: No module named 'torch'
$ docker exec hte-serve id
uid=1000(app) gid=1000(app) groups=1000(app)
$ docker exec hte-serve touch /models/probe
touch: cannot touch '/models/probe': Read-only file system
$ docker ps
... Up 9 minutes (healthy) ... hte-serve
```


The service's logic is tested without Docker, through FastAPI's test client:
an unavailable service, a model mounted later, predictions equal to the ONNX
model's, case-insensitive names and every kind of malformed request.

## Training in a container

The training job reads `params.yaml` and `data/plates` from a mounted folder
and writes the prepared data, the model and the ONNX graph back there; the
image keeps nothing.

```text
$ docker run --rm -v "${PWD}/train-run:/work" hte-lab-train:0.9.0
Plates [1, 2, 3]: 4599 wells, 4132 complete reactions (3306 train / 826 test)
Trained on 3306 reactions for 200 epochs, final loss 0.00183 -> models/mlp.pt
Exported models/mlp.onnx (opset 20); parity on 826 test reactions: max |diff| 2.29e-05%
```

The whole job took 40 s.

### The same seed gives another model on another system

Served side by side, the model trained on Windows and the one trained in the
Linux container predicted 53.99% and 53.14% for the same reaction; their
final training losses were 0.00180 and 0.00183. Same code, data and seed 42.
On one system training is reproducible bit for bit — HW6 re-trained the
model twice with identical metrics — but not across systems: their math
libraries add numbers in different orders, floating-point addition is not
associative, and a difference in the last digit of the first step grows over
10,400 steps. The two models are equally good, but they are different
models. The reference model should therefore be trained in one fixed
environment — the container — so that the same code and data give the same
model on any machine.

## Cleaning up

```text
$ docker system df
TYPE            TOTAL     ACTIVE    SIZE      RECLAIMABLE
Images          3         0         2.121GB   1.945GB (91%)
Build Cache     24        0         4.868GB   2.747GB
```

The build cache keeps rebuilds fast; `docker builder prune` frees the layers
no image refers to, and `docker image prune` removes untagged images.

## Problems met

- **Docker Desktop needs the Virtual Machine Platform feature**, which only an
  administrator can enable: `wsl --install --no-distribution` in an
  administrative PowerShell and a restart. Without the Docker Desktop
  application running, the `docker` command finds no engine
  (`failed to connect to the docker API at npipe:////./pipe/docker_engine`).
- **A SOCKS proxy in the environment broke the HTTP client.** The computer
  has `socks4://127.0.0.1:10808` set as a proxy; `httpx` reads proxies from
  the environment, does not support SOCKS4 and failed before sending a
  request. Requests to the local service use `trust_env=False`.
- **The first build took 11 minutes**, almost all of it downloading the
  Python base image over a slow connection; installing the packages took
  16 s, and rebuilds come from the cache.

## How to reproduce

```bash
docker build -f docker/serve.Dockerfile -t hte-lab-serve:0.9.0 .
docker build -f docker/train.Dockerfile -t hte-lab-train:0.9.0 .
docker images "hte-lab-*"
docker run -d --name hte-serve -p 8000:8000 -v "$PWD/models:/models:ro" hte-lab-serve:0.9.0
curl http://127.0.0.1:8000/health
```
