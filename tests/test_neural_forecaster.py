import numpy as np
import pandas as pd
import pytest
import torch

from trento_forecast.checkpoint import save_checkpoint
from trento_forecast.evaluation import rolling_origin_evaluate
from trento_forecast.neural_forecaster import NeuralForecaster
from trento_forecast.networks import LinearNet
from trento_forecast.scaling import Standardizer
from trento_forecast.training import History, TrainConfig, predict_scaled
from trento_forecast.windows import make_windows

SCALER = Standardizer(mean=14.21, std=7.84)
UNTIL = pd.Timestamp("2024-01-20 23:00", tz="UTC")


def weather(days: int = 40) -> pd.DataFrame:
    """A daily cycle plus slow drift and noise, so every hour has a different value."""
    index = pd.date_range("2024-01-01", periods=days * 24, freq="h", tz="UTC", name="time")
    rng = np.random.default_rng(0)
    hours = np.arange(len(index))
    temp = 10 + 5 * np.sin(2 * np.pi * (hours - 9) / 24) + np.cumsum(rng.normal(0, 0.2, len(index)))
    return pd.DataFrame({"temperature_2m": temp}, index=index)


def forecaster() -> NeuralForecaster:
    torch.manual_seed(0)  # an untrained model with random weights is enough to test the plumbing
    return NeuralForecaster(LinearNet(), SCALER, UNTIL)


def test_returns_24_finite_values_in_celsius():
    df = weather()
    out = forecaster()(df.iloc[:30 * 24])
    assert out.shape == (24,) and np.isfinite(out).all()


def test_matches_the_windows_used_in_training():
    # The most important check: at forecast time the model must see its input
    # laid out exactly as make_windows laid it out in training. An off-by-one
    # here would quietly feed it the wrong hours.
    df = weather()
    f = forecaster()
    p = 30 * 24  # origin row
    z = SCALER.transform(df["temperature_2m"].to_numpy())
    X, _ = make_windows(z, [p])
    via_training_path = SCALER.inverse(predict_scaled(f.model, X))[0]
    np.testing.assert_allclose(f(df.iloc[:p]), via_training_path, rtol=1e-6)


def test_ignores_everything_older_than_a_week():
    df = weather()
    f = forecaster()
    history = df.iloc[:30 * 24]
    changed = history.copy()
    changed.iloc[:-168, 0] = -50.0  # wreck everything except the last 168 hours
    np.testing.assert_array_equal(f(history), f(changed))


def test_refuses_origins_inside_its_own_training_period():
    df = weather()
    f = forecaster()
    # History ending at UNTIL means the origin is UNTIL + 1 hour: the first
    # hour the model never saw. That's allowed ...
    f(df.loc[:UNTIL])
    # ... one hour earlier, the origin is UNTIL itself, a value it was tuned on.
    with pytest.raises(ValueError, match="can't fairly forecast"):
        f(df.loc[:UNTIL - pd.Timedelta(hours=1)])


def test_refuses_gaps_and_missing_values_in_the_last_week():
    df = weather()
    history = df.iloc[:30 * 24]
    with pytest.raises(ValueError, match="gaps"):
        forecaster()(history.drop(history.index[-50]))
    broken = history.copy()
    broken.iloc[-10, 0] = np.nan
    with pytest.raises(ValueError, match="missing"):
        forecaster()(broken)


def test_loads_from_a_checkpoint_and_forecasts_identically(tmp_path):
    df = weather()
    f = forecaster()
    history = History(val_mae=[1.0], best_epoch=1)
    save_checkpoint(tmp_path / "m.pt", f.model, SCALER, UNTIL, TrainConfig(), history)
    loaded = NeuralForecaster.load(tmp_path / "m.pt")
    assert loaded.data_until == UNTIL and loaded.scaler == SCALER
    np.testing.assert_array_equal(loaded(df.iloc[:30 * 24]), f(df.iloc[:30 * 24]))


def test_plugs_into_the_evaluator():
    df = weather()
    result = rolling_origin_evaluate(df, forecaster(), test_days=5)
    assert len(result.forecasts) == 5 and not result.skipped_origins
