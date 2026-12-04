import numpy as np
import pandas as pd
import pytest
import torch

from trento_forecast.baselines import persistence, shifted_seasonal_naive
from trento_forecast.checkpoint import save_checkpoint
from trento_forecast.networks import MLP, LinearNet, LinearPlusMLP
from trento_forecast.neural_forecaster import NeuralForecaster
from trento_forecast.scaling import Standardizer
from trento_forecast.training import History, TrainConfig, mae_celsius, train


def test_shapes_and_weight_count():
    model = LinearNet()
    out = model(torch.zeros(32, 168))
    assert out.shape == (32, 24)
    # 24 x 168 weights plus 24 biases
    assert sum(p.numel() for p in model.parameters()) == 4056


def _with_weights(W: np.ndarray) -> LinearNet:
    model = LinearNet()
    with torch.no_grad():
        model.linear.weight.copy_(torch.tensor(W, dtype=torch.float32))
        model.linear.bias.zero_()
    return model


def _history(values: np.ndarray) -> pd.DataFrame:
    index = pd.date_range("2024-03-01", periods=len(values), freq="h", tz="UTC")
    return pd.DataFrame({"temperature_2m": values}, index=index)


def test_can_express_persistence_and_shifted_seasonal_naive_exactly():
    # The baselines are particular weight tables, so the linear model starts
    # from a family that already contains them. Training can only pick
    # something that fits the training years at least as well (in squared
    # error), though that isn't guaranteed to carry over to the test year.
    rng = np.random.default_rng(0)
    week = rng.normal(14.0, 7.0, size=168)
    x = torch.tensor(week, dtype=torch.float32)[None, :]

    # Persistence: every output copies the last input (column 167).
    W = np.zeros((24, 168))
    W[:, 167] = 1.0
    got = _with_weights(W)(x).detach().numpy()[0]
    np.testing.assert_allclose(got, persistence(_history(week)), rtol=1e-6)

    # Shifted seasonal naive: output h copies the same hour yesterday (column
    # 144 + h) and adds fade[h] times (last value - value 24 hours before it).
    fade = np.linspace(1.0, 0.0, 24)
    W = np.zeros((24, 168))
    for h in range(24):
        W[h, 144 + h] += 1.0
        W[h, 167] += fade[h]
        W[h, 143] -= fade[h]
    got = _with_weights(W)(x).detach().numpy()[0]
    np.testing.assert_allclose(got, shifted_seasonal_naive(_history(week)), rtol=1e-5)


# --- MLP ---------------------------------------------------------------------

@pytest.mark.parametrize("n_hidden, expected", [
    (1, 168 * 256 + 256 + 256 * 24 + 24),  # 49,432
    (2, 168 * 256 + 256 + 256 * 256 + 256 + 256 * 24 + 24),  # 115,224
    (3, 168 * 256 + 256 + 2 * (256 * 256 + 256) + 256 * 24 + 24),  # 181,016
])
def test_mlp_shapes_and_weight_count(n_hidden, expected):
    model = MLP(n_hidden=n_hidden)
    assert model(torch.zeros(32, 168)).shape == (32, 24)
    assert sum(p.numel() for p in model.parameters()) == expected


def test_mlp_needs_a_hidden_layer():
    with pytest.raises(ValueError, match="hidden layer"):
        MLP(n_hidden=0)


def test_mlp_without_dropout_keeps_its_old_layers():
    # Same layer positions as before dropout existed, so saved weights load
    # and a seeded run gives the same model it always did.
    keys = list(MLP(hidden=8, n_hidden=2).state_dict())
    assert keys == ["net.0.weight", "net.0.bias", "net.2.weight", "net.2.bias", "net.4.weight", "net.4.bias"]


def test_dropout_adds_no_weights_and_is_off_when_predicting():
    torch.manual_seed(0)
    plain, dropped = MLP(hidden=64), MLP(hidden=64, dropout=0.3)
    assert sum(p.numel() for p in plain.parameters()) == sum(p.numel() for p in dropped.parameters())

    x = torch.randn(16, 168)
    dropped.train()
    assert not torch.equal(dropped(x), dropped(x))  # a different random subset of units each call
    dropped.eval()
    assert torch.equal(dropped(x), dropped(x))  # all units on, nothing random


@pytest.mark.parametrize("p", [-0.1, 1.0])
def test_dropout_must_be_a_probability_below_one(p):
    with pytest.raises(ValueError, match="dropout"):
        MLP(dropout=p)


def test_mlp_checkpoint_round_trip(tmp_path):
    # The same save/load path the linear model uses must rebuild an MLP of
    # the right size from its name and config.
    torch.manual_seed(0)
    model = MLP(hidden=64, n_hidden=3)
    scaler = Standardizer(mean=14.21, std=7.84)
    until = pd.Timestamp("2024-01-20 23:00", tz="UTC")
    save_checkpoint(tmp_path / "mlp.pt", model, scaler, until, TrainConfig(), History(val_mae=[1.0], best_epoch=1))

    loaded = NeuralForecaster.load(tmp_path / "mlp.pt")
    assert isinstance(loaded.model, MLP) and loaded.model.config == model.config
    index = pd.date_range("2024-01-01", periods=30 * 24, freq="h", tz="UTC")
    history = pd.DataFrame({"temperature_2m": np.sin(np.arange(len(index)) / 4) * 5 + 10}, index=index)
    np.testing.assert_array_equal(loaded(history), NeuralForecaster(model, scaler, until)(history))


def test_the_bend_matters():
    # A pattern no weighted sum can follow: the answer is the size of the last
    # input, whatever its sign. Any straight line through a V misses badly; the
    # best a linear model can do is predict roughly the average everywhere.
    # ReLU units can build the V from two pieces: relu(x) + relu(-x) = |x|.
    rng = np.random.default_rng(0)
    def data(n):
        X = rng.normal(size=(n, 8))
        Y = np.repeat(np.abs(X[:, -1:]), 3, axis=1) + 0.02 * rng.normal(size=(n, 3))
        return X, Y
    X, Y = data(3000)
    Xv, Yv = data(500)
    scaler = Standardizer(mean=0.0, std=1.0)
    cfg = TrainConfig(lr=1e-2, max_epochs=60, patience=8)

    linear, _ = train(lambda: LinearNet(n_inputs=8, horizon=3), X, Y, Xv, Yv, scaler, cfg)
    mlp, _ = train(lambda: MLP(n_inputs=8, hidden=32, n_hidden=1, horizon=3), X, Y, Xv, Yv, scaler, cfg)

    linear_mae = mae_celsius(linear, Xv, Yv, scaler)
    mlp_mae = mae_celsius(mlp, Xv, Yv, scaler)
    assert linear_mae > 0.4  # stuck near "predict the average"
    assert mlp_mae < linear_mae / 4


# --- linear + MLP (skip connection) --------------------------------------------

def test_linear_plus_mlp_shapes_and_weight_count():
    model = LinearPlusMLP()
    assert model(torch.zeros(32, 168)).shape == (32, 24)
    assert sum(p.numel() for p in model.parameters()) == 4056 + 115_224


def test_linear_plus_mlp_is_the_linear_model_when_the_mlp_is_silent():
    # Zero the MLP's output layer and only the straight path is left, so the
    # model starts from everything the linear model can do.
    torch.manual_seed(0)
    model = LinearPlusMLP()
    with torch.no_grad():
        model.mlp.net[-1].weight.zero_()
        model.mlp.net[-1].bias.zero_()
    x = torch.randn(16, 168)
    torch.testing.assert_close(model(x), model.linear(x))


def test_linear_plus_mlp_checkpoint_round_trip(tmp_path):
    torch.manual_seed(0)
    model = LinearPlusMLP(hidden=32, n_hidden=1)
    scaler = Standardizer(mean=14.21, std=7.84)
    until = pd.Timestamp("2024-01-20 23:00", tz="UTC")
    save_checkpoint(tmp_path / "m.pt", model, scaler, until, TrainConfig(), History(val_mae=[1.0], best_epoch=1))
    loaded = NeuralForecaster.load(tmp_path / "m.pt")
    assert isinstance(loaded.model, LinearPlusMLP) and loaded.model.config == model.config
    x = torch.randn(4, 168)
    torch.testing.assert_close(loaded.model(x), model(x))
