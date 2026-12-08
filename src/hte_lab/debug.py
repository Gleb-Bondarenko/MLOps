"""A short training run with PyTorch's anomaly detection, for debugging.

Anomaly detection makes autograd remember where every operation of the
forward pass came from. If backward then produces a NaN, it raises an error
that points to the forward-pass line responsible, instead of letting the NaN
spread silently into the weights. It slows training down several times, so
it is switched on only here, never in the pipeline. The run writes no files.

Run as ``python -m hte_lab.debug``. With ``--breakpoint`` it stops in the
debugger after the first step, with the batch, the loss and the network in
scope; PYTHONBREAKPOINT=0 turns the stop off, so the same command also runs
unattended.
"""

import argparse
from dataclasses import replace

import torch

from hte_lab.features import ReagentEncoder
from hte_lab.model import TrainConfig, make_training, train_step
from hte_lab.pipeline.config import TRAIN_PATH, load_params, read_table
from hte_lab.reagents import ReagentCatalog


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Short training run in anomaly mode.")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--reactions", type=int, default=512)
    parser.add_argument("--breakpoint", action="store_true")
    args = parser.parse_args(argv)

    config = replace(TrainConfig.from_params(load_params("mlp")), epochs=args.epochs)
    train = read_table(TRAIN_PATH).head(args.reactions)
    features = ReagentEncoder(ReagentCatalog.default()).encode(train)
    setup = make_training(features, train["yield"].to_numpy(), config)
    print(f"Debug run: {len(train)} reactions, {config.epochs} epochs, anomaly mode on")

    with torch.autograd.detect_anomaly():
        for epoch in range(1, config.epochs + 1):
            setup.network.train()
            total = 0.0
            for step, (batch_features, batch_targets) in enumerate(setup.loader):
                loss = train_step(setup, batch_features, batch_targets)
                if not torch.isfinite(loss):
                    raise FloatingPointError(
                        f"epoch {epoch}, step {step}: the loss is {loss.item()}"
                    )
                if args.breakpoint and epoch == 1 and step == 0:
                    # Try: batch_features.shape, loss, setup.network,
                    # setup.network.layers[0].weight.grad.norm(); "c" continues.
                    breakpoint()
                total += loss.item() * len(batch_features)
            print(f"epoch {epoch}: loss {total / len(setup.dataset):.5f}")

    print("No anomalies: every loss and gradient stayed finite.")


if __name__ == "__main__":
    main()
