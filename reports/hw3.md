# HW3 — Data and Pipeline Versioning with DVC

## Task

1. Install DVC.
2. Configure a remote for the data.
3. Build a pipeline and data — minimal, but working.

## Why DVC in this project

The dataset is small (about 1.2 MB in total), so Git could store it. DVC is
used for what Git does not provide:

- **data versions tied to code versions:** every commit records which data
  the model was trained on, and any version can be restored;
- **a reproducible pipeline:** `dvc repro` rebuilds the prepared data, the
  model and the metrics from the raw data, re-running only the stages whose
  inputs changed;
- **metrics compared across versions** with `dvc metrics diff`.

## Remote storage: Backblaze B2

The remote is a private Backblaze B2 bucket accessed over the S3 protocol, so
the same configuration pattern applies to AWS S3, Yandex Object Storage or
MinIO.

```ini
[core]
    remote = b2
['remote "b2"']
    url = s3://gleb-hte-lab-dvc/hte-lab
    endpointurl = https://s3.us-east-005.backblazeb2.com
    region = us-east-005
```

- The application key is limited to this one bucket (principle of least
  privilege).
- The key ID and secret are stored with `dvc remote modify --local`, in
  `.dvc/config.local`, which Git ignores; `git check-ignore` confirmed it.
- Before the first push, the connection was tested by writing, reading and
  deleting a small object through DVC's own remote configuration.

Other options were considered. A local folder is not real external storage;
Google Drive now requires an own Google Cloud project with OAuth and a
re-login every 7 days in testing mode; DagsHub had closed registration at the
time of setup.

## Data versions

The screen was run on three plates. `scripts/fetch_plates.py` downloads the
original table from doylelab/rxnpredict at a pinned commit and saves each
plate as its own file, as if the lab delivered plates one by one:

```text
data/plates/
├── plate1.csv
├── plate2.csv
└── plate3.csv
```

The whole folder is tracked with `dvc add data/plates`. Its pointer file
`data/plates.dvc` is committed to Git; the files go to the DVC cache and the
remote.

| Version | Plates | Wells | Complete reactions | Commit |
|---|---|---|---|---|
| v1 | 1 | 1,527 | 1,252 | `254b8ff` |
| v2 | 1, 2 | 3,063 | 2,692 | `449e5d5` |
| v3 | 1, 2, 3 | 4,599 | 4,132 | `d2989fb` |

**Storage is deduplicated.** DVC stores files by content hash, and adding a
plate leaves the existing plate files unchanged. When v2 and v3 were pushed,
DVC uploaded five files each time — the new plate, the new folder listing and
the three re-built stage outputs — and never uploaded `plate1.csv` again.

**Data is reproducible across machines.** The script writes LF line endings
on every OS, so `plate1.csv` has the same MD5 hash
(`62f169e1e396bf87be9c3eb37dfc70c3`) on Windows and Linux.

## Pipeline

```text
     +-----------------+
     | data\plates.dvc |
     +-----------------+
              *
         +---------+
         | prepare |
         +---------+
         **        **
+-------+            *
| train |            *
+-------+            *
         **        **
        +----------+
        | evaluate |
        +----------+
```

| Stage | Inputs | Parameters | Outputs |
|---|---|---|---|
| `prepare` | raw plates, catalog, stage code | `test_size`, `seed` | `train.csv`, `test.csv` (DVC); `summary.json` (Git) |
| `train` | `train.csv`, stage code | `alpha` | `baseline.joblib` (DVC) |
| `evaluate` | model, `test.csv`, stage code | `top_fraction` | `baseline.json` (Git) |


- **prepare** drops control wells without an aryl halide or an additive,
  replaces reagent names with their catalog spelling, gives every reaction its
  index in the reaction space and makes a reproducible random 80/20 split. It
  stops with an error on an unknown reagent, a yield outside 0–100% or a
  repeated reaction.
- **train** fits the baseline: one-hot encoded reagents and ridge regression,
  so every reagent adds a fixed amount to the yield. It cannot capture
  interactions between reagents; it is the reference for stronger models in
  later homework.
- **evaluate** reports RMSE, MAE, R² and `top_recall`: if only the test
  reactions ranked in the model's top 10% were run, what share of the truly
  best 10% would be found.

Code files are declared as dependencies too, so a change in a stage's code
re-runs that stage and everything after it. Metric files use `cache: false`:
they are stored in Git, visible on GitHub and comparable between commits.

## Results

| Version | Train / test | RMSE | MAE | R² | Top-10% recall |
|---|---|---|---|---|---|
| v1 | 1,002 / 250 | 16.22 | 13.45 | 0.710 | 0.520 |
| v2 | 2,154 / 538 | 15.65 | 12.59 | 0.681 | 0.685 |
| v3 | 3,306 / 826 | 14.91 | 11.99 | 0.707 | 0.651 |

More data steadily lowers the absolute errors. R² dips at v2: plate 2 uses
different additives and has lower yields on average, which changes the
spread of the test yields that R² is relative to.

These numbers come from a different random test set for each version, so
they show the trend rather than a strict comparison. A fixed evaluation set,
for example a held-out plate, is planned for later homework.

## Checks of DVC behaviour

**Only changed stages re-run.** After `train.alpha` was changed from 1.0 to
10.0, `dvc status` reported changed parameters of `train` only, and
`dvc repro` skipped `prepare`:

```text
Stage 'prepare' didn't change, skipping
Running stage 'train':
Running stage 'evaluate':
```

The stronger regularisation made the model worse (RMSE 16.22 → 16.77,
R² 0.710 → 0.690). After `alpha` was set back to 1.0, DVC restored the
earlier results from its run cache without training:

```text
Stage 'train' is cached - skipping run, checking out outputs
Stage 'evaluate' is cached - skipping run, checking out outputs
```

**A second `dvc repro` with nothing changed does nothing:**
`Data and pipelines are up to date.`

**Old versions can be restored.** Checking out the v1 commit and running
`dvc checkout` brought back exactly `plate1.csv` and the v1 metrics
(RMSE 16.2154, top-10% recall 0.52); switching back restored v3.

## Problems met

- **Endpoint without a scheme.** The first remote configuration had
  `endpointurl = s3.us-east-005.backblazeb2.com`; S3 clients need a full URL,
  so it was changed to `https://...` before the first push.
- **A failed first push.** `dvc push` once stopped with
  `Could not connect to the endpoint URL`; the same command succeeded on
  retry, so it was a transient network error, not a configuration problem.

## How to reproduce

```bash
uv sync
uv run dvc pull                                       # with B2 access keys
# or, without access:
uv run python scripts/fetch_plates.py --plates 1 2 3
uv run dvc repro
uv run dvc metrics show
```
