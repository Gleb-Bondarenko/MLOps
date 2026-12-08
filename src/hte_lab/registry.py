"""The MLflow model registry: named, numbered versions of the yield model.

Tracking records what happened in every run; the registry says which models
are fit for use. A version is a number given once, at registration, and
never changes. An alias, such as ``champion``, is a movable pointer to one
version. A service asks for ``models:/hte-lab-yield-mlp@champion`` and needs
neither a run ID nor a file path: promoting a new model, or rolling back to an
old one, moves the alias and nothing else.

Run as ``python -m hte_lab.registry <command>``:
    register   register the newest MLP run (or --run-id) as a new version
    promote    point an alias at a version: --version 2 --alias champion
    list       all versions with their metrics, aliases and status
    predict    yields of a few test reactions from a version or an alias
"""

import argparse
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from hte_lab.pipeline.config import TEST_PATH, read_table
from hte_lab.reagents import ROLES, ReagentCatalog
from hte_lab.serving import OnnxYieldModel
from hte_lab.tracking import MODEL_URI_TAG, experiment_name, tracking_uri

REGISTERED_MODEL = "hte-lab-yield-mlp"
ARCHIVED_TAG = "archived"
SOURCE_RUN_TAG = "source_run"
MODEL_DESCRIPTION = (
    "Yield of Pd-catalysed Buchwald-Hartwig C-N couplings from the four "
    "reagents of a reaction: a PyTorch MLP exported to ONNX."
)


class RegistryError(Exception):
    """A request the registry cannot fulfil; the message says what to do."""


def client() -> Any:
    """An MLflow client for the project's tracking store."""
    import mlflow
    from mlflow.tracking import MlflowClient

    mlflow.set_tracking_uri(tracking_uri())
    return MlflowClient()


def newest_model_run(mlflow_client: Any, experiment: str) -> Any:
    """The most recent MLP run that logged an ONNX model."""
    found = mlflow_client.get_experiment_by_name(experiment)
    if found is not None:
        runs = mlflow_client.search_runs(
            [found.experiment_id],
            filter_string="tags.model = 'mlp'",
            order_by=["attributes.start_time DESC"],
            max_results=100,
        )
        for run in runs:
            if MODEL_URI_TAG in run.data.tags:
                return run
    raise RegistryError(
        f"No MLP run with a logged ONNX model in MLflow experiment "
        f"'{experiment}'. Run the pipeline with tracking on: uv run dvc repro."
    )


def describe(run: Any) -> str:
    """A version description built from its source run, not typed by hand."""
    params, metrics, tags = run.data.params, run.data.metrics, run.data.tags

    def metric(key: str) -> str:
        return f"{metrics[key]:.4f}" if key in metrics else "?"

    dirty = ", uncommitted changes" if tags.get("git.dirty") == "true" else ""
    return "\n".join(
        [
            f"MLP hidden_sizes=[{params.get('mlp.hidden_sizes', '?')}], "
            f"dropout={params.get('mlp.dropout', '?')}, "
            f"epochs={params.get('mlp.epochs', '?')}, "
            f"learning_rate={params.get('mlp.learning_rate', '?')}, "
            f"seed={params.get('mlp.seed', '?')}.",
            f"Test RMSE {metric('rmse')}, MAE {metric('mae')}, R2 {metric('r2')}, "
            f"top-10% recall {metric('top_recall')} on "
            f"{params.get('data.test_reactions', '?')} reactions.",
            f"Code: git {tags.get('git.commit', '?')[:12]} "
            f"({tags.get('git.branch', '?')}{dirty}). Data MD5: plates "
            f"{tags.get('data.plates.md5', '?')}, "
            f"test {tags.get('data.test.md5', '?')}.",
            "Input: float32 batch of 45 one-hot reagent features in the order "
            "stored in the graph's metadata; output: yield in percent, clipped "
            "to 0-100.",
            f"Source run: {run.info.run_id}.",
        ]
    )


def register(run_id: str | None = None, alias: str | None = "challenger") -> Any:
    """Register a run's ONNX model as a new version and point ``alias`` at it."""
    import mlflow

    mlflow_client = client()
    run = (
        mlflow_client.get_run(run_id)
        if run_id
        else newest_model_run(mlflow_client, experiment_name())
    )
    if MODEL_URI_TAG not in run.data.tags:
        raise RegistryError(f"Run {run.info.run_id} has no logged ONNX model.")

    version = mlflow.register_model(run.data.tags[MODEL_URI_TAG], REGISTERED_MODEL)
    if not mlflow_client.get_registered_model(REGISTERED_MODEL).description:
        mlflow_client.update_registered_model(
            REGISTERED_MODEL, description=MODEL_DESCRIPTION
        )
    mlflow_client.update_model_version(
        REGISTERED_MODEL, version.version, description=describe(run)
    )
    mlflow_client.set_model_version_tag(
        REGISTERED_MODEL, version.version, SOURCE_RUN_TAG, run.info.run_id
    )
    mlflow_client.set_model_version_tag(
        REGISTERED_MODEL, version.version, ARCHIVED_TAG, "false"
    )
    if alias:
        mlflow_client.set_registered_model_alias(
            REGISTERED_MODEL, alias, version.version
        )
    return mlflow_client.get_model_version(REGISTERED_MODEL, version.version)


def resolve(reference: str) -> Any:
    """The version a number ("3") or an alias ("champion") refers to.

    Raises:
        RegistryError: If there is no such version or alias; the message
            lists the aliases that exist.
    """
    from mlflow.exceptions import MlflowException

    mlflow_client = client()
    try:
        if reference.isdigit():
            return mlflow_client.get_model_version(REGISTERED_MODEL, reference)
        return mlflow_client.get_model_version_by_alias(REGISTERED_MODEL, reference)
    except MlflowException as error:
        try:
            aliases = sorted(
                mlflow_client.get_registered_model(REGISTERED_MODEL).aliases
            )
        except MlflowException:
            raise RegistryError(
                f"No model '{REGISTERED_MODEL}' is registered yet; "
                "register one first: python -m hte_lab.registry register."
            ) from error
        kind = "version" if reference.isdigit() else "alias"
        listed = ", ".join(f"@{a}" for a in aliases) or "none"
        raise RegistryError(
            f"'{REGISTERED_MODEL}' has no {kind} {reference!r} "
            f"(aliases: {listed}). Point an alias at a version with: "
            f"python -m hte_lab.registry promote --version N --alias {reference}"
        ) from error


def promote(version: str, alias: str = "champion") -> tuple[str | None, str]:
    """Point ``alias`` at ``version``; returns the previous and the new version.

    A version left without any alias is tagged archived=true: it stays in the
    registry and can be promoted again, but nothing points at it.
    """
    from mlflow.exceptions import MlflowException

    resolve(version)
    mlflow_client = client()
    try:
        previous = mlflow_client.get_model_version_by_alias(REGISTERED_MODEL, alias)
        previous_version: str | None = str(previous.version)
    except MlflowException:
        previous_version = None

    mlflow_client.set_registered_model_alias(REGISTERED_MODEL, alias, version)
    mlflow_client.set_model_version_tag(
        REGISTERED_MODEL, version, ARCHIVED_TAG, "false"
    )
    if previous_version and previous_version != version:
        left = mlflow_client.get_model_version(REGISTERED_MODEL, previous_version)
        if not left.aliases:
            mlflow_client.set_model_version_tag(
                REGISTERED_MODEL, previous_version, ARCHIVED_TAG, "true"
            )
    return previous_version, version


def load(reference: str, catalog: ReagentCatalog) -> OnnxYieldModel:
    """Download a version's ONNX graph and open it with ONNX Runtime."""
    import mlflow

    version = resolve(reference)
    folder = mlflow.artifacts.download_artifacts(
        artifact_uri=f"models:/{REGISTERED_MODEL}/{version.version}",
        dst_path=tempfile.mkdtemp(prefix="hte-lab-model-"),
    )
    graphs = sorted(Path(folder).rglob("*.onnx"))
    if not graphs:
        raise RegistryError(f"Version {version.version} holds no ONNX file.")
    return OnnxYieldModel(graphs[0], catalog)


def versions() -> list[dict[str, str]]:
    """Every registered version with its test metrics, aliases and status."""
    mlflow_client = client()
    rows = []
    found = mlflow_client.search_model_versions(f"name='{REGISTERED_MODEL}'")
    for number in sorted(int(v.version) for v in found):
        # Search results leave out aliases; fetching each version fills them in.
        version = mlflow_client.get_model_version(REGISTERED_MODEL, str(number))
        run_id = version.tags.get(SOURCE_RUN_TAG, version.run_id)

        run = mlflow_client.get_run(run_id)
        rows.append(
            {
                "version": str(version.version),
                "hidden_sizes": run.data.params.get("mlp.hidden_sizes", "?"),
                "dropout": run.data.params.get("mlp.dropout", "?"),
                "rmse": f"{run.data.metrics.get('rmse', float('nan')):.4f}",
                "r2": f"{run.data.metrics.get('r2', float('nan')):.4f}",
                "aliases": ", ".join(sorted(version.aliases)) or "-",
                "archived": version.tags.get(ARCHIVED_TAG, "-"),
            }
        )
    return rows


def markdown_table(rows: list[dict[str, str]]) -> str:
    """Rows of equal keys as a Markdown table."""
    if not rows:
        return "(no versions)"
    header = list(rows[0])
    lines = ["| " + " | ".join(header) + " |", "|---" * len(header) + "|"]
    lines += ["| " + " | ".join(row[key] for key in header) + " |" for row in rows]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="The project's MLflow model registry.")
    commands = parser.add_subparsers(dest="command", required=True)

    register_cmd = commands.add_parser("register", help="register a run's model")
    register_cmd.add_argument("--run-id", default=None)
    register_cmd.add_argument("--alias", default="challenger")

    promote_cmd = commands.add_parser("promote", help="point an alias at a version")
    promote_cmd.add_argument("--version", required=True)
    promote_cmd.add_argument("--alias", default="champion")

    commands.add_parser("list", help="list the registered versions")

    predict_cmd = commands.add_parser("predict", help="predict test reactions")
    predict_cmd.add_argument("--model", default="champion", help="alias or version")
    predict_cmd.add_argument("--rows", type=int, default=5)
    args = parser.parse_args(argv)

    try:
        if args.command == "register":
            version = register(args.run_id, args.alias)
            source = version.tags[SOURCE_RUN_TAG]
            print(f"registered version {version.version} (run {source})")
            if args.alias:
                print(f"alias: {args.alias} -> {version.version}")
        elif args.command == "promote":
            previous, new = promote(args.version, args.alias)
            print(f"{REGISTERED_MODEL}: {args.alias}: {previous or '-'} -> {new}")
        elif args.command == "list":
            print(markdown_table(versions()))
        else:
            model = load(args.model, ReagentCatalog.default())
            test = read_table(TEST_PATH).head(args.rows)
            predicted = model.predict(test[list(ROLES)])
            version = resolve(args.model)
            print(f"{REGISTERED_MODEL} @ {args.model} = version {version.version}")
            for measured, value in zip(test["yield"], predicted, strict=True):
                print(f"  measured {measured:6.2f}%   predicted {value:6.2f}%")
            print(f"mean |error| {np.mean(np.abs(test['yield'] - predicted)):.2f}%")
            print(f"torch imported in this process: {'torch' in sys.modules}")
    except RegistryError as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(2) from error


if __name__ == "__main__":
    main()
