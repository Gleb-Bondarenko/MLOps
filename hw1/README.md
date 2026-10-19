
# Homework 1 — Python Project Setup

## 1. Objective

The objective of this assignment was to create a Python project with a reproducible development environment and configure the following tools:

- `uv` for dependency management and virtual environment setup;
- `Ruff` for linting and code formatting;
- `ty` for static type checking;
- `pytest` for automated testing.

## 2. Implementation

A minimal Python package named `mlops_hw1` was created using the `src` layout.

The project implements a chemical utility function that calculates the pH of an aqueous solution from the hydronium ion concentration.

The calculation follows the equation:

pH = -log10([H3O+])

The concentration is expressed in mol/L. The function validates its input and raises a `ValueError` if the concentration is not positive.

The implementation uses the Python standard library. Project dependencies and development tools are configured in `pyproject.toml`, while `uv.lock` records the resolved dependency versions.

## 3. Project Structure

```text
hw1/
├── README.md
├── pyproject.toml
├── uv.lock
├── src/
│   └── mlops_hw1/
│       ├── __init__.py
│       └── main.py
└── tests/
    └── test_main.py
```

## 4. Validation and Results

The project was tested locally using Python 3.13.9.

| Check | Command | Result |
|---|---|---|
| Dependency synchronization | `uv sync` | Passed |
| Application execution | `uv run python -m mlops_hw1.main` | Passed |
| Linting | `uv run ruff check .` | Passed |
| Formatting | `uv run ruff format --check .` | Passed |
| Static type checking | `uv run ty check` | Passed |
| Automated tests | `uv run pytest` | 5 passed |

The application produced the following results:

| Hydronium concentration (mol/L) | Calculated pH | Interpretation |
|---:|---:|---|
| 1.0 × 10⁻³ | 3.00 | Acidic solution |
| 1.0 × 10⁻⁷ | 7.00 | Neutral water at approximately 25 °C |
| 1.0 × 10⁻⁹ | 9.00 | Basic solution |

The automated tests cover acidic, neutral, and basic solutions, as well as invalid zero and negative concentrations.

All five tests passed. Ruff reported no linting errors, the formatting check succeeded, and `ty` completed static type checking without errors.

## 5. Conclusion

The assignment was completed successfully. A Python project was configured using `uv`, with Ruff and `ty` integrated into the development workflow. Automated tests validate the pH calculation and its input handling.

The project demonstrates basic Python project organization, dependency management, code quality checks, static type checking, and automated testing.
