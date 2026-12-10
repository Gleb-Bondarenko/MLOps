# Extra — Continuous integration

An addition after HW11 that automates
the checks run by hand before every merge.

## Task

Run the project's checks automatically on every change: linting, types,
tests, the data pipeline and the container image. Make a pull request whose
checks fail impossible to merge.

## Why

Before every merge so far, the checks ran by hand: `ruff`, `ty`, `pytest`,
`uv lock --check`. Whatever depends on remembering is sometimes forgotten:
`uv.lock` was left at the old version three times, and once a release branch
went out without the work it was meant to carry. Continuous integration runs
the same checks on GitHub's machines for every pull request and every push
to `main` or `develop`, and shows the result on the pull request itself.

## The workflow

`.github/workflows/ci.yml` has four jobs. Each runs on its own fresh
Ubuntu machine, and the four run in parallel:

| Job | Steps | What it catches |
|---|---|---|
| Lint and lock file | `uv lock --check`, `ruff format --check`, `ruff check` | a stale lock file, unformatted code, unsorted imports |
| Types and tests | `ty check`, `pytest` with the 85% coverage threshold | type errors, failing tests, falling coverage |
| DVC pipeline is up to date | `dvc pull` from B2, then `dvc status` | a stage's code changed without `dvc repro` |
| Service image | build the image, run it | an image that does not build, runs as root, carries PyTorch or does not answer |

The choices:

- **Triggers.** Every pull request, pushes to `main` and `develop`, and a
  button for a manual run. A new push to the same branch cancels the run
  still going (`concurrency`).
- **Least privilege.** The run's token may only read the repository
  (`permissions: contents: read`).
- **The same tools as on the laptop and in the images.** uv is pinned to the
  minor version of the Docker images (0.13), and every `uv sync` uses
  `--locked`: install exactly `uv.lock`, or fail.
- **Only what a job needs.** Lint and the DVC job install the dev group
  alone, without PyTorch or MLflow; only the test job installs everything,
  because `ty` checks every import. uv's cache keeps the downloads between
  runs.
- **Findings on the code.** Ruff prints in GitHub's format, so its findings
  appear as annotations on the lines of the pull request.
- **The image checks from HW8**, now automatic: uid 1000, `import torch`
  must fail, `/live` answers 200 and `/health` 503, because the image has no
  model. The container's log is printed even when a step fails.

`tests/test_ci.py` checks the workflow without GitHub: it runs on pull
requests and on the two long-lived branches, dependencies come from the lock
file, uv matches the Docker images, and secrets reach steps only through
`env:`. PyYAML reads the workflow's bare `on:` key as the boolean `True`,
as YAML 1.1 does with on, off, yes and no; GitHub does not, but the test has
to ask for `workflow[True]`. The suite has 212 tests.

`.github/dependabot.yml` asks Dependabot for a pull request into `develop`
once a month when an action used in the workflow has a new release.

## A read-only key as a secret

The DVC job needs the data from Backblaze B2. The key in
`.dvc/config.local` can write and delete, so CI got its own application key,
read-only and limited to the project's bucket. It is stored as two
repository secrets, `B2_KEY_ID` and `B2_APPLICATION_KEY`, set with
`gh secret set`, which reads the value without echoing it. The workflow
passes them only to the `dvc pull` step, as the standard
`AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY` variables; GitHub masks
their values in the log.

## The first run found a real problem

On the pull request that added the workflow, three jobs passed and the DVC
job failed. `dvc status` reported three stages out of date:

```text
evaluate:      changed deps: src/hte_lab/tracking.py
export_onnx:   changed deps: src/hte_lab/serving.py
evaluate_mlp:  changed deps: src/hte_lab/tracking.py, src/hte_lab/serving.py
```

`tracking.py` changed in HW9 (the git commit from the environment inside
containers) and `serving.py` in HW10 (the model's hash), and `dvc repro` had
not run since. `dvc status` exits with 0 even when stages are out of date,
so the job reads its JSON output and fails unless it is empty. `dvc repro`
skipped `prepare`, `train` and `train_mlp`, re-ran the three stages, and
every number came out the same:

| | RMSE | MAE | R² | top-10% recall |
|---|---|---|---|---|
| baseline | 14.9055 | 11.9879 | 0.7069 | 0.6506 |
| MLP | 5.0876 | 3.5951 | 0.9659 | 0.8916 |

ONNX and PyTorch still agree to 1.53e-05% on 826 test reactions. Only eight
lines of `dvc.lock`, the hashes of the dependencies, changed. This time the
code changes did not affect the results; had they done so, the repository
would have carried metrics the current code no longer produces, and nothing
but this check would have noticed. After `dvc push` and a commit of
`dvc.lock`, the second run passed:

```text
✓  CI/DVC pipeline is up to date (pull_request)   23s
✓  CI/Lint and lock file (pull_request)
✓  CI/Service image (pull_request)                28s
✓  CI/Types and tests (pull_request)              2m35s
```

## Branch rules: a failing pull request cannot be merged

Until now the checks only reported. A ruleset makes them required. It is
kept in the repository, `.github/rulesets/main-and-develop.json`, and
created from that file through GitHub's API:

```bash
gh api -X POST repos/Gleb-Bondarenko/MLOps/rulesets --input .github/rulesets/main-and-develop.json
```

For `main` and `develop` it forbids deleting the branch and rewriting its
history (`push --force`), requires a pull request with no approvals (the
project has one author), and requires the four checks to pass. The rule
applies to the repository's owner as well; nobody is on a bypass list. A
direct push was refused:

```text
$ git commit --allow-empty -m "test: direct push to develop"
$ git push
remote: error: GH013: Repository rule violations found for refs/heads/develop.
remote: - Changes must be made through a pull request.
```

Merging with administrator rights was refused as well: `gh pr merge --admin`
answered `Repository rule violations found: Required status check "Types and
tests" is in progress`. Nobody is on the ruleset's bypass list, so the owner
has no way around the checks either; a rule that can be skipped "just this
once" protects nothing.


This changes the Gitflow of this project in one place: a release now goes
back into `develop` through a pull request instead of a local merge and a
push.

## Dependabot's first pull request

As soon as its configuration reached `develop`, Dependabot opened a pull
request moving `actions/checkout` from v5 to v7. Three checks passed; the DVC
job failed, because `dvc pull` found no key. GitHub runs workflows for
Dependabot's pull requests with a read-only token and without the
repository's Actions secrets: such a pull request brings in code the project
did not write, and that code must not reach the keys. Dependabot has a
store of secrets of its own; the same read-only B2 key was added there
(`gh secret set --app dependabot`), the failed job was run again, and with
four checks passed the update was merged. It is the cycle the configuration
is for: an update arrives as an ordinary pull request, and CI decides
whether it is safe.

## Problems met

- **CRLF.** Files created on Windows had CRLF line endings; Git warned and
  stored them with LF, as `.gitattributes` (`eol=lf`) requires, so CI saw
  the same files as Linux containers.
- **"No checks reported".** Asked right after a push, `gh pr checks` found no
  run yet: GitHub registers a run a few seconds after the push.
- **A ruleset not created at first.** The first attempt was planned in the
  browser and did not happen; creating it from a file in the repository
  leaves a record of what was set, as for everything else here.

## How to reproduce

```bash
gh secret set B2_KEY_ID              # a read-only B2 key for the bucket
gh secret set B2_APPLICATION_KEY
gh api -X POST repos/Gleb-Bondarenko/MLOps/rulesets --input .github/rulesets/main-and-develop.json
gh pr create --base develop          # the workflow runs on the pull request
gh pr checks --watch
gh run view --log-failed             # the log of the steps that failed
```