import numpy as np
import pandas as pd
import pytest

from trento_forecast.baselines import Climatology, shifted_seasonal_naive

from test_evaluation import make_data  # synthetic data where temperature = UTC hour


def test_shifted_seasonal_naive_matches_hand_calculation():
    # Two days: the first is 10 °C all day, the second 12 °C all day except its
    # last hour, 15 °C. Shift = 15 (latest) - 10 (24 hours earlier) = 5,
    # applied fully at horizon 1 and not at all at horizon 24.
    index = pd.date_range("2024-01-01", periods=49, freq="h", tz="UTC")
    temp = np.r_[10.0, np.full(24, 10.0), np.full(24, 12.0)]
    temp[-1] = 15.0
    history = pd.DataFrame({"temperature_2m": temp}, index=index)

    forecast = shifted_seasonal_naive(history)

    yesterday = temp[-24:]
    assert forecast[0] == pytest.approx(yesterday[0] + 5.0)  # 17
    assert forecast[-1] == pytest.approx(yesterday[-1])  # 15, no shift left
    assert forecast[11] == pytest.approx(yesterday[11] + 5.0 * (1 - 11 / 23))


def test_shifted_seasonal_naive_equals_seasonal_naive_when_nothing_changed():
    history = make_data(days=5)
    np.testing.assert_allclose(shifted_seasonal_naive(history), np.arange(24.0))


def test_climatology_recovers_a_fixed_daily_cycle():
    train = make_data(days=400)  # every day identical: temperature = hour
    clim = Climatology(train)
    history = make_data(days=420).iloc[: 410 * 24]  # origin after the training data ends
    np.testing.assert_allclose(clim(history), np.arange(24.0))


def test_climatology_refuses_to_forecast_inside_its_training_period():
    train = make_data(days=400)
    clim = Climatology(train)
    with pytest.raises(ValueError, match="can't fairly forecast"):
        clim(train.iloc[: 300 * 24])
