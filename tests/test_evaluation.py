import numpy as np
import pandas as pd
import pytest

from trento_forecast.baselines import persistence, seasonal_naive
from trento_forecast.evaluation import rolling_origin_evaluate


def make_data(days: int, start: str = "2024-01-01") -> pd.DataFrame:
    """Synthetic hourly data where temperature equals the UTC hour (0, 1, ... 23).

    Every day is identical, so the right answers can be worked out by hand.
    """
    index = pd.date_range(start, periods=days * 24, freq="h", tz="UTC", name="time")
    return pd.DataFrame({
        "temperature_2m": index.hour.astype(float),
        "relative_humidity_2m": 70.0,
        "surface_pressure": 1000.0,
    }, index=index)


class SpyForecaster:
    """Records the last timestamp of every history it's given."""

    def __init__(self):
        self.last_seen = []

    def __call__(self, history):
        self.last_seen.append(history.index[-1])
        return np.zeros(24)


def test_forecaster_never_sees_the_origin_or_later():
    data = make_data(days=400)
    spy = SpyForecaster()
    result = rolling_origin_evaluate(data, spy, test_days=365)

    assert len(spy.last_seen) == 365
    for origin, last_seen in zip(result.forecasts.index, spy.last_seen):
        # The newest hour handed over must be exactly one hour before the
        # origin: anything later is a leak, anything earlier is withheld data.
        assert last_seen == origin - pd.Timedelta(hours=1)


def test_origins_are_daily_midnights_covering_the_last_365_days():
    data = make_data(days=400)
    result = rolling_origin_evaluate(data, persistence, test_days=365)
    origins = result.forecasts.index

    assert len(origins) == 365
    assert (origins.hour == 0).all()
    assert origins[0] == data.index[-365 * 24]  # first hour of the test period
    assert origins[-1] + pd.Timedelta(hours=23) == data.index[-1]  # last forecast ends at the last hour


def test_seasonal_naive_is_perfect_when_every_day_is_identical():
    result = rolling_origin_evaluate(make_data(days=30), seasonal_naive, test_days=10)
    assert result.overall["MAE"] == 0
    assert result.overall["RMSE"] == 0


def test_persistence_errors_match_hand_calculation():
    # Persistence repeats the 23:00 value (23) for the whole day. At horizon h
    # the actual is h - 1, so the error is 23 - (h - 1) = 24 - h.
    result = rolling_origin_evaluate(make_data(days=30), persistence, test_days=10)

    expected = pd.Series(24.0 - np.arange(1, 25), index=pd.RangeIndex(1, 25, name="horizon"))
    pd.testing.assert_series_equal(result.by_horizon["MAE"], expected, check_names=False)
    pd.testing.assert_series_equal(result.by_horizon["RMSE"], expected, check_names=False)

    errors = np.arange(24.0)  # 23, 22, ... 0 in some order
    assert result.overall["MAE"] == pytest.approx(errors.mean())  # 11.5
    assert result.overall["RMSE"] == pytest.approx(np.sqrt((errors**2).mean()))  # about 13.42


def test_origin_with_missing_actuals_is_skipped_and_reported():
    data = make_data(days=30)
    bad_origin = data.index[-24 * 3]  # midnight three days before the end
    data.loc[bad_origin + pd.Timedelta(hours=5), "temperature_2m"] = np.nan

    result = rolling_origin_evaluate(data, persistence, test_days=10)
    assert result.skipped_origins == [bad_origin]
    assert len(result.forecasts) == 9


def test_wrong_forecast_length_is_rejected():
    with pytest.raises(ValueError, match="shape"):
        rolling_origin_evaluate(make_data(days=30), lambda history: np.zeros(23), test_days=10)


def test_data_with_a_gap_is_rejected():
    data = make_data(days=30).drop(pd.Timestamp("2024-01-10 05:00", tz="UTC"))
    with pytest.raises(ValueError, match="gaps"):
        rolling_origin_evaluate(data, persistence, test_days=10)
