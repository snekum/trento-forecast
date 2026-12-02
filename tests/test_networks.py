import numpy as np
import pandas as pd
import torch

from trento_forecast.baselines import persistence, shifted_seasonal_naive
from trento_forecast.networks import LinearNet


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
