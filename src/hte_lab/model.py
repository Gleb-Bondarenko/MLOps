"""Neural-network yield model: a multilayer perceptron on one-hot reagents.

Unlike the additive baseline, hidden layers let the network learn
interactions between reagents, e.g. a ligand that works well only with
aryl iodides. Yields are learned as fractions (0-1) and reported in percent.
"""

import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Self

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.profiler import record_function
from torch.utils.data import BatchSampler, DataLoader, Dataset, RandomSampler

from hte_lab.features import ReagentEncoder
from hte_lab.reagents import ReagentCatalog

YIELD_SCALE = 100.0


@dataclass(frozen=True)
class TrainConfig:
    """Architecture and training settings, read from params.yaml."""

    hidden_sizes: tuple[int, ...] = (128, 64)
    dropout: float = 0.1
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 64
    epochs: int = 200
    seed: int = 42

    def __post_init__(self) -> None:
        if not self.hidden_sizes or any(size <= 0 for size in self.hidden_sizes):
            raise ValueError("hidden_sizes must be a non-empty list of positive ints")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        if self.learning_rate <= 0 or self.weight_decay < 0:
            raise ValueError("learning_rate must be > 0 and weight_decay >= 0")
        if self.batch_size <= 0 or self.epochs <= 0:
            raise ValueError("batch_size and epochs must be positive")

    @classmethod
    def from_params(cls, params: dict[str, Any]) -> Self:
        return cls(
            hidden_sizes=tuple(int(size) for size in params["hidden_sizes"]),
            dropout=float(params["dropout"]),
            learning_rate=float(params["learning_rate"]),
            weight_decay=float(params["weight_decay"]),
            batch_size=int(params["batch_size"]),
            epochs=int(params["epochs"]),
            seed=int(params["seed"]),
        )

    def to_params(self) -> dict[str, Any]:
        params = asdict(self)
        params["hidden_sizes"] = list(self.hidden_sizes)
        return params


class ReactionDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Pairs of (features, yield fraction) served to a DataLoader."""

    def __init__(self, features: np.ndarray, yields: np.ndarray) -> None:
        if len(features) != len(yields):
            raise ValueError("features and yields must have the same length")
        self.features = torch.as_tensor(features, dtype=torch.float32)
        self.targets = torch.as_tensor(
            np.asarray(yields) / YIELD_SCALE, dtype=torch.float32
        ).unsqueeze(1)

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, index: int | list[int]) -> tuple[torch.Tensor, torch.Tensor]:
        """One reaction, or a whole batch when given a list of indices."""
        return self.features[index], self.targets[index]


class YieldMLP(nn.Module):
    """[Linear -> ReLU -> Dropout] for every hidden layer, then Linear to 1."""

    def __init__(
        self, n_features: int, hidden_sizes: tuple[int, ...], dropout: float
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        width = n_features
        for size in hidden_sizes:
            layers += [nn.Linear(width, size), nn.ReLU(), nn.Dropout(dropout)]
            width = size
        layers.append(nn.Linear(width, 1))
        self.layers = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


def set_seed(seed: int) -> None:
    """Seed every random generator used in training."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


PHASES = ("forward", "backward", "optimizer_step")


def batch_loader(
    dataset: ReactionDataset, batch_size: int, seed: int
) -> DataLoader[tuple[torch.Tensor, torch.Tensor]]:
    """Shuffled batches, each taken from the dataset with one indexing call.

    A default DataLoader fetches a batch one reaction at a time and then
    stacks the pieces, which costs more than the network itself for a batch
    of 64 small rows. Here the sampler hands the dataset a whole list of
    indices, and ``batch_size=None`` turns off the stacking. The sampler and
    the loader share one seeded generator, exactly as ``shuffle=True`` would
    set them up, so the batches are the same as before, in the same order.
    """
    generator = torch.Generator().manual_seed(seed)
    sampler = BatchSampler(
        RandomSampler(dataset, generator=generator), batch_size, drop_last=False
    )
    return DataLoader(dataset, sampler=sampler, batch_size=None, generator=generator)


@dataclass
class TrainingSetup:
    """Everything a training step needs, built in one fixed, seeded order."""

    dataset: ReactionDataset
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor]]
    network: YieldMLP
    optimizer: torch.optim.Optimizer
    loss_fn: nn.Module


def make_training(
    features: np.ndarray, yields: np.ndarray, config: TrainConfig
) -> TrainingSetup:
    """Seed the generators, then build data, network and optimizer.

    The order matters: the network's initial weights are drawn from the
    global generator right after seeding, so the same config always starts
    from the same weights and sees the batches in the same order.
    """
    set_seed(config.seed)
    dataset = ReactionDataset(features, yields)
    loader = batch_loader(dataset, config.batch_size, config.seed)

    network = YieldMLP(features.shape[1], config.hidden_sizes, config.dropout)
    optimizer = torch.optim.Adam(
        network.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    return TrainingSetup(dataset, loader, network, optimizer, nn.MSELoss())


def train_step(
    setup: TrainingSetup, batch_features: torch.Tensor, batch_targets: torch.Tensor
) -> torch.Tensor:
    """One optimisation step on one batch; returns the batch loss.

    Each phase is wrapped in ``record_function``, so the PyTorch profiler can
    report how the step's time splits between them. Without a profiler the
    labels cost next to nothing.
    """
    setup.optimizer.zero_grad()
    with record_function("forward"):
        loss = setup.loss_fn(setup.network(batch_features), batch_targets)
    with record_function("backward"):
        loss.backward()
    with record_function("optimizer_step"):
        setup.optimizer.step()
    return loss.detach()


def train_network(
    features: np.ndarray, yields: np.ndarray, config: TrainConfig
) -> tuple[YieldMLP, list[float]]:
    """Train with Adam on mean squared error.

    Returns:
        The trained network in evaluation mode and the mean training loss of
        every epoch.
    """
    setup = make_training(features, yields, config)
    history: list[float] = []
    for _ in range(config.epochs):
        setup.network.train()
        total = 0.0
        for batch_features, batch_targets in setup.loader:
            loss = train_step(setup, batch_features, batch_targets)
            total += loss.item() * len(batch_features)
        history.append(total / len(setup.dataset))

    setup.network.eval()
    return setup.network, history


def predict_yields(network: YieldMLP, features: np.ndarray) -> np.ndarray:
    """Predicted yields in percent, clipped to the physical range 0-100%."""
    network.eval()
    with torch.no_grad():
        output = network(torch.as_tensor(features, dtype=torch.float32))
    return np.clip(output.squeeze(1).numpy() * YIELD_SCALE, 0.0, 100.0)


class MLPYieldModel:
    """A trained network together with the encoder it needs to predict."""

    def __init__(
        self, network: YieldMLP, encoder: ReagentEncoder, config: TrainConfig
    ) -> None:
        self.network = network
        self.encoder = encoder
        self.config = config

    @classmethod
    def fit(
        cls, reactions: pd.DataFrame, config: TrainConfig, catalog: ReagentCatalog
    ) -> tuple[Self, list[float]]:
        """Train on a table with reagent columns and a ``yield`` column."""
        encoder = ReagentEncoder(catalog)
        features = encoder.encode(reactions)
        network, history = train_network(
            features, reactions["yield"].to_numpy(), config
        )
        return cls(network, encoder, config), history

    def predict(self, reactions: pd.DataFrame) -> np.ndarray:
        return predict_yields(self.network, self.encoder.encode(reactions))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        checkpoint = {
            "state_dict": self.network.state_dict(),
            "config": self.config.to_params(),
            "feature_names": self.encoder.feature_names,
        }
        torch.save(checkpoint, path)

    @classmethod
    def load(cls, path: Path, catalog: ReagentCatalog) -> Self:
        """Load a saved model; the catalog must match the one it was trained on.

        Raises:
            ValueError: If the model was trained on a different catalog.
        """
        checkpoint = torch.load(path, weights_only=True)
        encoder = ReagentEncoder(catalog)
        if checkpoint["feature_names"] != encoder.feature_names:
            raise ValueError("the model was trained on a different reagent catalog")
        config = TrainConfig.from_params(checkpoint["config"])
        network = YieldMLP(encoder.n_features, config.hidden_sizes, config.dropout)
        network.load_state_dict(checkpoint["state_dict"])
        network.eval()
        return cls(network, encoder, config)
