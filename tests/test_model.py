from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader

from hte_lab.model import (
    MLPYieldModel,
    ReactionDataset,
    TrainConfig,
    YieldMLP,
    batch_loader,
    predict_yields,
    train_network,
)
from hte_lab.reagents import ROLES, ReagentCatalog

pytestmark = pytest.mark.unit

TINY = TrainConfig(
    hidden_sizes=(16,), dropout=0.0, learning_rate=0.01, batch_size=16, epochs=30
)


def toy_data(n: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """Binary features with a yield that depends on the first two of them."""
    rng = np.random.default_rng(0)
    features = rng.integers(0, 2, size=(n, 10)).astype(np.float32)
    yields = 10.0 + 40.0 * features[:, 0] + 20.0 * features[:, 1]
    return features, yields.astype(np.float64)


class TestTrainConfig:
    def test_params_round_trip(self) -> None:
        config = TrainConfig(hidden_sizes=(8, 4), dropout=0.2, epochs=3)
        assert TrainConfig.from_params(config.to_params()) == config

    def test_params_use_plain_lists(self) -> None:
        assert TrainConfig().to_params()["hidden_sizes"] == [128, 64]

    @pytest.mark.parametrize(
        "bad",
        [
            {"hidden_sizes": ()},
            {"hidden_sizes": (8, 0)},
            {"dropout": 1.0},
            {"learning_rate": 0.0},
            {"weight_decay": -1.0},
            {"batch_size": 0},
            {"epochs": 0},
        ],
    )
    def test_rejects_invalid_values(self, bad: dict) -> None:
        with pytest.raises(ValueError):
            TrainConfig(**bad)


class TestReactionDataset:
    def test_items_are_features_and_yield_fractions(self) -> None:
        features, yields = toy_data(8)
        dataset = ReactionDataset(features, yields)
        x, y = dataset[3]
        assert len(dataset) == 8
        assert x.shape == (10,)
        assert y.shape == (1,)
        assert y.item() == pytest.approx(yields[3] / 100)

    def test_works_with_a_dataloader(self) -> None:
        features, yields = toy_data(10)
        loader = DataLoader(ReactionDataset(features, yields), batch_size=4)
        sizes = [len(batch_x) for batch_x, _ in loader]
        assert sizes == [4, 4, 2]

    def test_rejects_different_lengths(self) -> None:
        features, yields = toy_data(8)
        with pytest.raises(ValueError):
            ReactionDataset(features, yields[:5])


class TestYieldMLP:
    def test_output_shape(self) -> None:
        network = YieldMLP(10, (16, 8), dropout=0.1)
        assert network(torch.zeros(5, 10)).shape == (5, 1)

    def test_layers_follow_hidden_sizes(self) -> None:
        network = YieldMLP(10, (16, 8), dropout=0.1)
        linear = [m for m in network.modules() if isinstance(m, nn.Linear)]
        assert [(m.in_features, m.out_features) for m in linear] == [
            (10, 16),
            (16, 8),
            (8, 1),
        ]


class TestBatchLoader:
    def test_a_list_of_indices_gives_a_batch(self) -> None:
        dataset = ReactionDataset(*toy_data(8))
        x, y = dataset[[5, 1, 2]]
        assert x.shape == (3, 10)
        assert y.shape == (3, 1)
        assert torch.equal(x[0], dataset[5][0])

    def test_same_batches_as_a_shuffling_dataloader(self) -> None:
        """Two epochs of the fast loader equal those of shuffle=True."""
        dataset = ReactionDataset(*toy_data(50))
        fast = batch_loader(dataset, batch_size=16, seed=7)
        classic = DataLoader(
            dataset,
            batch_size=16,
            shuffle=True,
            generator=torch.Generator().manual_seed(7),
        )
        for _ in range(2):
            pairs = list(zip(fast, classic, strict=True))
            assert [len(b[0]) for b, _ in pairs] == [16, 16, 16, 2]
            for (fast_x, fast_y), (classic_x, classic_y) in pairs:
                assert torch.equal(fast_x, classic_x)
                assert torch.equal(fast_y, classic_y)


class TestTraining:
    def test_loss_decreases(self) -> None:
        features, yields = toy_data()
        network, history = train_network(features, yields, TINY)
        assert len(history) == TINY.epochs
        assert history[-1] < history[0] / 5
        assert not network.training

    def test_learns_the_toy_rule(self) -> None:
        features, yields = toy_data()
        network, _ = train_network(features, yields, replace(TINY, epochs=200))
        errors = np.abs(predict_yields(network, features) - yields)
        assert errors.mean() < 3.0

    def test_same_seed_gives_same_model(self) -> None:
        features, yields = toy_data()
        first, _ = train_network(features, yields, TINY)
        second, _ = train_network(features, yields, TINY)
        np.testing.assert_array_equal(
            predict_yields(first, features), predict_yields(second, features)
        )

    def test_different_seed_gives_different_model(self) -> None:
        features, yields = toy_data()
        first, _ = train_network(features, yields, TINY)
        second, _ = train_network(features, yields, replace(TINY, seed=1))
        assert not np.array_equal(
            predict_yields(first, features), predict_yields(second, features)
        )

    def test_predictions_are_clipped_to_0_100(self) -> None:
        network = YieldMLP(10, (4,), dropout=0.0)
        last = network.layers[-1]
        assert isinstance(last, nn.Linear)
        assert last.bias is not None
        with torch.no_grad():
            last.bias.fill_(5.0)  # 500% before clipping
        features, _ = toy_data(4)
        assert predict_yields(network, features).tolist() == [100.0] * 4


class TestMLPYieldModel:
    def test_fit_and_predict(self, synthetic_reactions: pd.DataFrame) -> None:
        catalog = ReagentCatalog.default()
        model, history = MLPYieldModel.fit(synthetic_reactions, TINY, catalog)
        predictions = model.predict(synthetic_reactions[list(ROLES)])
        assert predictions.shape == (len(synthetic_reactions),)
        assert len(history) == TINY.epochs

    def test_save_and_load_give_same_predictions(
        self, synthetic_reactions: pd.DataFrame, tmp_path: Path
    ) -> None:
        catalog = ReagentCatalog.default()
        model, _ = MLPYieldModel.fit(synthetic_reactions, TINY, catalog)
        path = tmp_path / "models" / "mlp.pt"
        model.save(path)

        loaded = MLPYieldModel.load(path, catalog)

        assert loaded.config == TINY
        np.testing.assert_array_equal(
            loaded.predict(synthetic_reactions), model.predict(synthetic_reactions)
        )

    def test_load_rejects_a_different_catalog(
        self, synthetic_reactions: pd.DataFrame, tmp_path: Path
    ) -> None:
        catalog = ReagentCatalog.default()
        model, _ = MLPYieldModel.fit(synthetic_reactions, TINY, catalog)
        path = tmp_path / "mlp.pt"
        model.save(path)

        reagents = [
            catalog.get(role, name) for role in ROLES for name in catalog.names(role)
        ]
        smaller = ReagentCatalog(reagents[:-1])
        with pytest.raises(ValueError, match="different reagent catalog"):
            MLPYieldModel.load(path, smaller)
