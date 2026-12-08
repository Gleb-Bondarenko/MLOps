"""Compare model settings across runs repeated with several seeds.

A single run cannot separate a real effect of a setting from training noise:
with another seed the same setting gives a slightly different model. Runs
repeated with several seeds measure that noise. Pairing the runs by seed, so
that both settings start from the same initial weights and batch order,
removes the part of the noise that the two settings share.

Run as ``python -m hte_lab.compare --factor mlp.dropout``: it reads the MLflow
runs of one experiment and prints Markdown tables, ready for a report.
"""

import argparse
import math
from dataclasses import dataclass

import pandas as pd
from scipy import stats

from hte_lab.tracking import experiment_name, tracking_uri

METRICS = ("rmse", "mae", "r2", "top_recall")
LOWER_IS_BETTER = {"rmse", "mae"}


def load_runs(experiment: str, model: str = "mlp") -> pd.DataFrame:
    """Parameters and metrics of one model's runs, one row per run.

    Columns are named as in the run, without MLflow's ``params.`` and
    ``metrics.`` prefixes: ``mlp.dropout``, ``rmse`` and so on. An unknown
    experiment gives an empty table.
    """
    import mlflow
    from mlflow.tracking import MlflowClient

    mlflow.set_tracking_uri(tracking_uri())
    if MlflowClient().get_experiment_by_name(experiment) is None:
        return pd.DataFrame()
    runs = mlflow.search_runs(
        experiment_names=[experiment],
        filter_string=f"tags.model = '{model}'",
        output_format="pandas",
    )
    columns = [c for c in runs.columns if c.startswith(("params.", "metrics."))]
    return runs[columns].rename(columns=lambda c: c.split(".", 1)[1])


def levels(values: pd.Series) -> list[str]:
    """Distinct values of a parameter, in numeric order when they are numbers."""
    unique = [str(value) for value in values.dropna().unique()]
    try:
        return sorted(unique, key=float)
    except ValueError:
        return sorted(unique)


def summarize(
    runs: pd.DataFrame, factor: str, metrics: tuple[str, ...] = METRICS
) -> pd.DataFrame:
    """Number of runs, mean and standard deviation of every metric per level.


    The standard deviation is the sample one (n - 1): it estimates how much a
    metric moves from seed to seed.
    """
    table = runs.groupby(factor)[list(metrics)].agg(["mean", "std"])
    table.insert(0, ("runs", ""), runs.groupby(factor).size())
    return table.loc[levels(runs[factor])]


@dataclass(frozen=True)
class PairedDifference:
    """How a metric changes from one level of a factor to another, seed by seed.

    ``mean`` and ``std`` describe ``other - baseline`` over the pairs;
    ``p_value`` is from a paired t-test and is NaN with fewer than two pairs.
    ``better`` counts the pairs in which ``other`` is better.
    """

    metric: str
    baseline: str
    other: str
    pairs: int
    mean: float
    std: float
    p_value: float
    better: int


def paired_difference(
    runs: pd.DataFrame,
    factor: str,
    pair_by: str,
    metric: str,
    baseline: str,
    other: str,
) -> PairedDifference:
    """Compare two levels of ``factor`` on runs that share a ``pair_by`` value."""
    table = runs.pivot_table(index=pair_by, columns=factor, values=metric)
    pairs = table[[baseline, other]].dropna()
    difference = pairs[other] - pairs[baseline]
    p_value = math.nan
    if len(pairs) >= 2 and difference.std() > 0:
        p_value = float(stats.ttest_rel(pairs[other], pairs[baseline]).pvalue)
    improved = difference < 0 if metric in LOWER_IS_BETTER else difference > 0
    return PairedDifference(
        metric=metric,
        baseline=baseline,
        other=other,
        pairs=len(pairs),
        mean=float(difference.mean()),
        std=float(difference.std()),
        p_value=p_value,
        better=int(improved.sum()),
    )


def format_summary(summary: pd.DataFrame, factor: str) -> str:
    """The summary as a Markdown table with ``mean ± std`` cells."""
    metrics = [m for m in summary.columns.get_level_values(0).unique() if m != "runs"]
    lines = [
        f"| {factor} | runs | " + " | ".join(metrics) + " |",
        "|---" * (len(metrics) + 2) + "|",
    ]
    for level, row in summary.iterrows():
        cells = [f"{row[(m, 'mean')]:.4f} ± {row[(m, 'std')]:.4f}" for m in metrics]
        runs = int(row[("runs", "")])
        lines.append(f"| {level} | {runs} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def format_paired(
    differences: list[PairedDifference], factor: str, pair_by: str
) -> str:
    """Paired differences as a Markdown table."""
    first = differences[0]
    lines = [
        f"Paired by {pair_by}: difference = "
        f"({factor}={first.other}) - ({factor}={first.baseline})",
        "",
        "| metric | pairs | mean difference | std | p-value "
        f"| better at {first.other} |",
        "|---|---|---|---|---|---|",
    ]
    for d in differences:
        lines.append(
            f"| {d.metric} | {d.pairs} | {d.mean:+.4f} | {d.std:.4f} | "
            f"{d.p_value:.3f} | {d.better} of {d.pairs} |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Compare settings across MLflow runs repeated with several seeds."
    )
    parser.add_argument("--factor", required=True, help="parameter, e.g. mlp.dropout")
    parser.add_argument("--pair-by", default="mlp.seed", help="parameter to pair on")
    parser.add_argument("--experiment", default=None, help="MLflow experiment")
    parser.add_argument("--model", default="mlp", choices=["mlp", "baseline"])
    args = parser.parse_args(argv)
    experiment = args.experiment or experiment_name()

    runs = load_runs(experiment, args.model)
    if runs.empty or args.factor not in runs.columns:
        raise SystemExit(
            f"No {args.model} runs with parameter {args.factor} "
            f"in MLflow experiment '{experiment}'."
        )

    print(f"{len(runs)} {args.model} runs in MLflow experiment '{experiment}'\n")
    print(format_summary(summarize(runs, args.factor), args.factor))

    found = levels(runs[args.factor])
    if args.pair_by in runs.columns and len(found) >= 2:
        for other in found[1:]:
            differences = [
                paired_difference(
                    runs, args.factor, args.pair_by, metric, found[0], other
                )
                for metric in METRICS
            ]
            print()
            print(format_paired(differences, args.factor, args.pair_by))


if __name__ == "__main__":
    main()
