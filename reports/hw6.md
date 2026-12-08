# HW6 — DVC Experiments and Profiling

## Task

1. Run experiments with DVC: vary parameters without editing `params.yaml`,
   collect the results in one table.
2. Profile training: where the time goes, what allocates memory, the
   profiler's own cost; check gradients and debug a training run.

## Part 1. Is the dropout effect real?

In HW5 the network without dropout was slightly worse than with it: test RMSE
5.26 against 5.09. That was one run each, with one seed. The seed sets the
initial weights and the order of batches, so with another seed the same
configuration gives a slightly different model. Without knowing how much the
RMSE moves from seed to seed, a difference of 0.17 can be neither called an
effect nor dismissed as noise.

### Design

Ten experiments: five seeds × two dropout values (0.0 and 0.1), every other
parameter at its default. Each seed is run with both dropout values, so the
runs can be compared in pairs that start from the same initial weights and
see the batches in the same order — like testing two catalysts on the same
batch of substrate.

```powershell
foreach ($seed in 1..5) {
    foreach ($dropout in "0.0", "0.1") {
        uv run dvc exp run --temp -S "mlp.seed=$seed" -S "mlp.dropout=$dropout"
    }
}
```

`-S` overrides one parameter for one experiment; `--temp` runs it in a
temporary copy of the repository, so the working copy stays untouched. DVC
took `prepare`, `train` and `evaluate` from its cache and re-ran only the two
MLP stages: nine experiments took 7.5 minutes, about 50 s each.

### Linking DVC experiments and MLflow runs

Experiments that run in a temporary copy needed three changes to tracking:

- The default MLflow store, `sqlite:///mlflow.db`, is a relative path: each
  copy would get its own database and lose it with the copy. The study set
  `MLFLOW_TRACKING_URI` to the absolute path of the main database.
- DVC passes the experiment's name to every stage in `DVC_EXP_NAME`. A run is
  now named after it, e.g. `mlp-brisk-ryas`, and tagged `dvc.experiment`, so a
  row of `dvc exp show` and an MLflow run are easy to match.
- `MLFLOW_EXPERIMENT_NAME` sends the runs of one study to their own MLflow
  experiment, `dropout-seeds`, apart from everyday runs.

The tests clear these variables before every test, so a study running in the
same terminal cannot leak into them.

### Results

`dvc exp show --only-changed` lists the ten experiments with their seed,
dropout and metrics. `python -m hte_lab.compare --factor mlp.dropout` reads
the same runs from MLflow and summarises them:

| mlp.dropout | runs | rmse | mae | r2 | top_recall |
|---|---|---|---|---|---|
| 0.0 | 5 | 5.5711 ± 0.1139 | 3.8659 ± 0.0394 | 0.9590 ± 0.0017 | 0.8843 ± 0.0137 |
| 0.1 | 5 | 5.1298 ± 0.1566 | 3.6304 ± 0.1056 | 0.9653 ± 0.0021 | 0.8892 ± 0.0054 |

Paired by seed, difference = (dropout 0.1) − (dropout 0.0):

| metric | pairs | mean difference | std | p-value | better at 0.1 |
|---|---|---|---|---|---|
| rmse | 5 | −0.4413 | 0.1810 | 0.005 | 5 of 5 |
| mae | 5 | −0.2354 | 0.0789 | 0.003 | 5 of 5 |
| r2 | 5 | +0.0062 | 0.0025 | 0.005 | 5 of 5 |
| top_recall | 5 | +0.0048 | 0.0137 | 0.475 | 2 of 5 |

![Test RMSE of every seed with and without dropout](images/hw6_dropout_seeds.png)


- **The effect is real.** Dropout 0.1 lowers the test RMSE for every seed, on
  average by 0.44 points of yield; a paired t-test gives p = 0.005. MAE and R²
  agree.
- **Seed noise is about 0.1–0.16 points of RMSE.** The HW5 difference of 0.17
  was within it, so one run could not decide. It also underestimated the
  effect: one pair can miss in either direction.
- **The mechanism is overfitting.** Without dropout the final training loss
  is about 0.0005, with it about 0.0018 — a tighter fit to the training
  reactions and a worse fit to the test ones.
- **Top-10% recall shows no effect.** The means differ by 0.005, less than
  one of the 83 top reactions. Dropout makes predictions more accurate on
  average, but both networks find the same best reactions; a metric over 83
  reactions, which moves in steps of 0.012, is too coarse to separate them.
- **Pairing helped less than expected.** The spread of the paired differences
  (0.18) is close to the spread within each group: dropout draws random
  numbers for its masks, so two runs with the same seed soon follow different
  paths. The effect is large enough that this does not change the conclusion.

## Part 2. Profiling the training loop

A training step has four phases: fetching a batch, the forward pass, the
backward pass and the optimizer step. They are labelled with
`torch.profiler.record_function` in the pipeline's own training step, so the
profiler measures the code that runs in `dvc repro`, not a copy of it. To
make that possible, `model.py` was first split into `make_training` (data,
network and optimizer, built in a fixed, seeded order) and `train_step`; the
pipeline re-ran and gave exactly the same metrics.

`python -m hte_lab.profiling` skips 2 steps, records and discards 3 warm-up
steps and reports 10. It also times the same steps without the profiler,
writes a trace, the CPU and memory tables, and checks the gradients.

### Before: where the time went

| phase | batch 64, ms/step | batch 512, ms/step | growth for 8× batch |
|---|---|---|---|
| data loading | 2.25 | 15.83 | ×7.0 |
| forward | 1.50 | 3.88 | ×2.6 |
| backward | 1.41 | 1.93 | ×1.4 |
| optimizer step | 2.66 | 2.05 | ≈ constant |

![Trace of profiled training steps](images/hw6_trace.png)

The trace in [Perfetto](https://ui.perfetto.dev) shows the ten recorded
steps, each split into the four labelled phases and the operations inside.

How each phase grows with the batch size points to the cause:

- **The optimizer step is constant**: Adam updates the network's parameters,
  and their number does not depend on the batch.
- **The arithmetic grows slowly**: matrix products are vectorised, so 512
  rows cost little more than 64.
- **Data loading grows in proportion to the batch.** The CPU table shows
  `aten::select` called 128 times per step: the default DataLoader fetches
  each reaction separately — features and target, 64 times — and then stacks
  them. That design suits datasets read from disk example by example, such as
  images; here the whole dataset already sits in memory as one tensor.

Memory is negligible (megabytes); the gradient norm after the last step is
0.10 at batch 64 and 0.064 at batch 512 (averaged over more reactions, the
gradient is less noisy), with no NaN or infinity.

### Fix: one indexing call per batch

`batch_loader` gives the dataset a whole list of indices at once:
`BatchSampler(RandomSampler(...))` yields lists of 64 indices,
`features[indices]` returns the batch in one operation, and `batch_size=None`
turns off the stacking. The sampler and the loader share one seeded
generator, exactly as `shuffle=True` sets them up, so **the batches are the
same, in the same order**. A test compares every batch of two epochs with
those of a `shuffle=True` DataLoader, and the re-trained model gave exactly
the same metrics as before.

![Time per step by phase before and after the fix](images/hw6_profile_phases.png)

| batch | before | after | faster by |
|---|---|---|---|
| 64 | 3.83 ms | 3.40 ms | 11% |
| 512 | 10.67 ms | 6.96 ms | 35% |


Times are per step without the profiler, from single runs of 15 steps.

### The profiler's own cost

Under the profiler data loading shrank sixfold at batch 64, yet a real step
became only 11% faster. The profiler adds a few microseconds to **every**
operation it records, so a phase made of many tiny operations — the old
data loading, 128 of them per step — looked heavier than it was. The cost
itself shows it: a step was 6.5× slower under the profiler before the fix,
5.6× after it and 3.2× at batch 512, where the operations are fewer and
larger. The profiler shows where to look; only plain timing shows how much a
change gains.

### Remaining time and next steps

At batch 64 the optimizer step is now the largest phase and forward plus
backward take about half of the step: for a network this small, time goes to
the per-operation overhead rather than to arithmetic. Two further levers
change the training itself and would need the same seed-repeated comparison
as dropout: a larger batch (fewer updates per epoch, different
generalisation) and Adam's `foreach` or `fused` implementations (fewer
operations, different rounding).

### Debug run

`python -m hte_lab.debug --breakpoint` trains on 512 reactions for 3 epochs
with `torch.autograd.detect_anomaly()`, which makes a NaN in backward raise an
error pointing to the forward-pass line that caused it; a NaN or infinity in
the loss stops the run with the epoch and step. `breakpoint()` stops in `pdb`
after the first step:

```text
(Pdb) p batch_features.shape
torch.Size([64, 45])
(Pdb) p loss
tensor(0.0219)
(Pdb) p setup.network.layers[0].weight.grad.norm()
tensor(0.0206)
(Pdb) c
epoch 1: loss 0.02004
epoch 2: loss 0.01450
epoch 3: loss 0.01125
No anomalies: every loss and gradient stayed finite.
```

The initial loss of 0.0219 is an error of about 15 points of yield
(√0.0219 ≈ 0.148 as a fraction). With `PYTHONBREAKPOINT=0` the same command
runs without stopping.

## Problems met

- **The DVC queue did not run on Windows.** `dvc exp run --queue` accepted
  the ten experiments, but the Celery workers that execute the queue exited
  at once (`0 active, 0 idle`) and no experiment started. The experiments ran
  with `--temp` instead: the same temporary copies, one after another in the
  foreground, without background workers.
- **Temporary copies could not be deleted.** In each copy `uv run` built its
  own environment from hard links into uv's cache — other names for the same
  files as in the main `.venv`. Windows refuses to delete a file that a
  running program uses under any of its names, and the Ruff server of VS Code
  and the MLflow UI were running from the main environment. Pointing
  `UV_PROJECT_ENVIRONMENT` at the main environment, with `UV_NO_SYNC=1`, made
  the copies reuse it; it also saved 20 s of installation per experiment.
- **Profiler shares mislead.** See *The profiler's own cost*: gains were
  measured without the profiler.

## How to reproduce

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

uv run python -m hte_lab.profiling
uv run python -m hte_lab.profiling --batch-size 512 --output-dir profiling/batch512
uv run python -m hte_lab.debug --breakpoint
```
