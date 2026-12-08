# HW7 — Model Registry and ONNX Export

## Task

1. Keep versions of the model in the MLflow model registry: register them
   from runs, mark the one in use with an alias, load a model by alias or
   version, promote and roll back.
2. Export the model to ONNX, check that the exported graph gives the same
   predictions, and run it without PyTorch.

## Why a registry and why ONNX

Tracking (HW5) answers "what happened in this run"; after dozens of runs the
question becomes "which model is fit for use". The registry answers it with
two kinds of names:

- a **version** is a number given once, at registration, and never changed:
  version 1 always means the same file;
- an **alias** is a movable pointer to a version. `champion` is the model in
  use, `challenger` a candidate. A service asks for
  `models:/hte-lab-yield-mlp@champion` and knows neither a run ID nor a path,
  so promoting a model or rolling back moves the alias and changes no code.

ONNX is a framework-neutral file format for a computation graph, run by ONNX
Runtime. A prediction service does not train, so it needs neither autograd
nor optimizers, and without PyTorch the container of HW8 will be several
times smaller. ONNX is part of the course assignment and a common industry
choice for serving: the same file runs from Python, C#, Java, C++ or a
browser, and can be converted further, e.g. for TensorRT or OpenVINO.

## Design

### Export as a pipeline stage

`export_onnx` runs between `train_mlp` and `evaluate_mlp`:

- **The graph answers in percent.** It wraps the network in a module that adds
  the last step of `predict_yields` — scaling to percent and clipping to
  0–100% — so the file gives the same numbers as the PyTorch model.
- **Dynamic batch axis.** The export is traced on an example batch of 8
  reactions with the first axis declared dynamic, so one file serves one
  reaction or a whole plate.
- **Self-describing file.** The order of the 45 reagent features is stored in
  the graph's metadata. The serving code reads it and compares it with the
  reagent catalog before the first prediction: a model and a catalog that
  disagree would otherwise give plausible but wrong yields.
- **Parity check.** The stage predicts every test reaction with PyTorch and
  with ONNX Runtime and fails if any yield differs by more than 0.001 points;
  the result is a DVC metric, `metrics/onnx_parity.json`. A broken export
  cannot reach the registry.

PyTorch 2.15 exports through `torch.export` (`dynamo=True`), which builds the
graph with ONNX Script; the graph is written in ONNX opset 20.

### Serving without PyTorch

`hte_lab.serving.OnnxYieldModel` needs only the reagent encoder, NumPy and
ONNX Runtime. A test runs it in a separate Python process and checks that
`torch` is not among the loaded modules.

### Runs log the ONNX model

The registry accepts MLflow models, not loose files, so `evaluate_mlp` logs
the graph with `mlflow.onnx.log_model`, with a signature (a float32 batch of
shape `(-1, 45)` in, `(-1, 1)` out) and an explicit requirement on
`onnxruntime`. The model's URI is kept in the run's `model.uri` tag.

### Registry as a release step

Registration and promotion are commands, not pipeline stages: an alias can
move at any time without a commit, so a stage that depended on it would
never be up to date, and putting a model into use is a decision for a
person. `python -m hte_lab.registry` has four commands:

| Command | What it does |
|---|---|
| `register [--run-id ID] [--alias A]` | registers the newest MLP run's ONNX model (or a given run's) as a new version; alias `challenger` by default |
| `promote --version N [--alias A]` | points an alias, `champion` by default, at a version |
| `list` | every version with its architecture, test RMSE and R², aliases and status |
| `predict [--model REF]` | yields of a few test reactions from an alias or version, without torch |


- **Descriptions are generated**, not typed: architecture, test metrics, git
  commit and branch, data hashes and the expected input, taken from the
  source run. A hand-written description can drift from the truth; this one
  cannot.
- **A version left without aliases is tagged `archived=true`.** It stays in
  the registry and can be promoted again, but nothing points at it.
- **Unknown aliases give a usable error**: the existing aliases and the
  command that creates the missing one, with exit code 2.

The registry itself lives in `mlflow.db`, not in Git: promotion needs no
commit, and the history of aliases is recovered from version descriptions
and tags.

## Results

### Parity

| Model | Test reactions | Max \|difference\| | Mean \|difference\| | Opset |
|---|---|---|---|---|
| MLP 128 × 64 (pipeline) | 826 | 0.0000153 points | 0.0000014 points | 20 |
| MLP 256 × 128 (challenger) | 826 | 0.0000229 points | — | 20 |

The tolerance is 0.001 points of yield; the differences come from the order
of floating-point additions in float32, which keeps about seven significant
digits.

### The registry

![Versions of hte-lab-yield-mlp in the MLflow UI](images/hw7_registry.png)

Version 1 is the pipeline's model. Version 2 is a challenger from a single
DVC experiment with wider hidden layers:

```bash
uv run dvc exp run --temp -S "mlp.hidden_sizes=[256,128]"
uv run python -m hte_lab.registry register
```

| Version | Hidden layers | RMSE, % | MAE, % | R² | Top-10% recall | Alias |
|---|---|---|---|---|---|---|
| 1 | 128, 64 | 5.0876 | 3.595 | 0.9659 | 0.892 | champion |
| 2 | 256, 128 | 5.0670 | 3.437 | 0.9661 | 0.904 | challenger |

![Versions 1 and 2 compared in the MLflow UI](images/hw7_compare.png)

MLflow compares the versions side by side: the input and output schemas,
recorded by the signature, are identical, so either version can replace the
other in a service without any change to the client.


### Should version 2 be promoted?

Not on this evidence. Its RMSE is lower by 0.02, while HW6 measured that
the seed alone moves the RMSE by 0.11–0.16: the gain is five to eight times
smaller than the noise. The top-10% recall differs by one reaction of 83.
`predict` on the first five test reactions looked far better for version 2
(mean error 0.72% against 2.26%), which is an anecdote, not a measurement.
The rule adopted: **a challenger becomes champion only if its RMSE is lower
by more than the seed noise**, best established with seed-repeated runs as
in HW6.

### Promotion and rollback

The lifecycle was still rehearsed:

```text
$ python -m hte_lab.registry promote --version 2
hte-lab-yield-mlp: champion: 1 -> 2        # version 1 left without aliases: archived=true
$ python -m hte_lab.registry predict --model champion --rows 3
hte-lab-yield-mlp @ champion = version 2
...
torch imported in this process: False
$ python -m hte_lab.registry promote --version 1
hte-lab-yield-mlp: champion: 2 -> 1        # version 1 archived=false again
```

A client asking for `@champion` got version 2 and then version 1 again
without any change of its own. Asking for an alias that does not exist:

```text
error: 'hte-lab-yield-mlp' has no alias 'production' (aliases: @challenger,
@champion). Point an alias at a version with: python -m hte_lab.registry
promote --version N --alias production
```

## Problems met


- **An emoji broke the export in a subprocess.** The exporter prints its
  progress with ✅. The end-to-end test captures each stage's output, and on
  Windows a captured stream uses the cp1252 code page, which has no such
  character: `UnicodeEncodeError`, after the export itself had succeeded.
  `verbose=False` turns the progress off; the stage prints its own summary.
- **MLflow 3 numbers versions with integers.** `ModelVersion.version` is `1`,
  not `"1"` as in MLflow 2; the tests compare it as text.
- **Search results carry no aliases.** `search_model_versions` returns
  versions without their aliases; `list` fetches each version with
  `get_model_version`, which includes them.
- **MLflow fixes an experiment's file store when the experiment is created.**
  The `dropout-seeds` experiment of HW6 was created from inside a temporary
  DVC copy, and all its runs stored their files there. Metrics and parameters
  are in the database and safe, but the files would have gone with the copy.
  The challenger here was therefore recorded into `hte-lab-yields`, created
  from the repository root, and the README now says to create experiments
  there.
- **Harmless warnings.** `torchvision is not installed` comes from the
  exporter preparing rules for vision operators the project does not use;
  `Failed to resolve installed pip version` from MLflow describing the
  model's environment, where uv installs no pip.

## How to reproduce

```bash
uv run dvc repro                                   # export_onnx and the parity metric
uv run dvc metrics show
uv run python -m hte_lab.registry register --alias champion
uv run python -m hte_lab.registry list
uv run python -m hte_lab.registry predict --model champion
```
