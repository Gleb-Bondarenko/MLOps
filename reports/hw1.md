# HW1 — Python Project Setup

## Task

Set up a Python project with a reproducible environment:

1. initialise the project with **uv** (`pyproject.toml`, `uv.lock`,
   `.python-version`);
2. configure the **Ruff** linter and formatter;
3. configure the **ty** type checker;
4. cover at least one function with **pytest** tests;
5. document how to run the project and the checks.

## About this version

The first version of this homework was a placeholder: a pH calculator in a
separate `hw1/` folder, written before the course project was chosen. It was
replaced by the final project, the virtual HTE lab, so that every homework
builds on the same codebase. The placeholder stays in the git history.

## What was done

The project lives in the repository root, so later homework (DVC, MLflow,
Docker, CI) can extend it without moving files.

```text
.
├── .python-version         # 3.13
├── pyproject.toml
├── uv.lock
├── src/hte_lab/
│   ├── __init__.py
│   ├── cli.py              # entry point: uv run hte-lab
│   └── metrics.py          # top_indices, top_fraction_recall
└── tests/
    ├── test_cli.py
    └── test_metrics.py
```

The project was created with `uv init --package`, which uses the `src/`
layout: tests import the installed package rather than files next to them, so
a missing file in the package shows up as a failing test.

Development tools are installed as a dev dependency group with
`uv add --dev pytest ruff ty` and are pinned in `uv.lock`.

### The first function

`top_fraction_recall(yields, tested, fraction)` answers the main question of
an optimisation campaign: what share of the best reactions in the search space
has been tested so far. With `fraction=0.05` it reports how many of the top 5%
of reactions the campaign has found. This metric will later compare the model
that chooses experiments with random selection.

Invalid input raises `ValueError`: an empty search space, a non-finite yield,
a fraction outside (0, 1] or an index outside the search space.

### Tool settings

| Tool | Setting | Why |
|---|---|---|
| Ruff | `target-version = "py313"` | matches `requires-python` |
| Ruff | rules `E`, `F`, `I`, `UP`, `B` | style errors, bugs, import order, modern syntax, common pitfalls |
| ty | `python-version = "3.13"` | same version as the runtime |
| pytest | `testpaths = ["tests"]` | collect tests only from `tests/` |

## How to run

```bash
uv sync
uv run hte-lab
```

Expected output:

```text
Tested 3 of 10 reactions
Top-20% recall: 0.50
```

## Checks

| Check | Command | Result |
|---|---|---|
| Tests | `uv run pytest` | 16 passed |
| Lint | `uv run ruff check .` | All checks passed |
| Format | `uv run ruff format --check .` | 5 files already formatted |
| Types | `uv run ty check` | All checks passed |