"""Rolling-origin evaluation: score any forecaster on the test year, one
forecast per day, the way it would have been used in real time."""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from trento_forecast.interface import HORIZON, TARGET, Forecaster


@dataclass
class EvaluationResult:
    forecasts: pd.DataFrame  # one row per origin, columns = horizon 1..24
    actuals: pd.DataFrame  # same shape: what really happened
    skipped_origins: list[pd.Timestamp] = field(default_factory=list)

    @property
    def errors(self) -> pd.DataFrame:
        # Forecast minus actual, so a positive error means the forecast was too warm.
        return self.forecasts - self.actuals

    @property
    def by_horizon(self) -> pd.DataFrame:
        e = self.errors
        return pd.DataFrame({
            "MAE": e.abs().mean(),
            "RMSE": np.sqrt((e**2).mean()),
        }).rename_axis("horizon")

    @property
    def overall(self) -> pd.Series:
        # Pool all origin x horizon errors. Overall RMSE is the square root of
        # the mean of every squared error, which is not the same as averaging
        # the 24 per-horizon RMSEs.
        e = self.errors.to_numpy().ravel()
        return pd.Series({"MAE": np.abs(e).mean(), "RMSE": np.sqrt((e**2).mean())})


def test_origins(index: pd.DatetimeIndex, test_days: int, horizon: int = HORIZON) -> pd.DatetimeIndex:
    """Every 00:00 UTC in the last `test_days` days whose full forecast window
    lies inside the data."""
    last_full_origin = (index.max() - pd.Timedelta(hours=horizon - 1)).floor("D")
    test_start = last_full_origin - pd.Timedelta(days=test_days - 1)
    return pd.date_range(test_start, last_full_origin, freq="D")


test_origins.__test__ = False  # starts with "test_" but isn't a pytest test


def rolling_origin_evaluate(
    data: pd.DataFrame,
    forecaster: Forecaster,
    *,
    target: str = TARGET,
    horizon: int = HORIZON,
    test_days: int = 365,
) -> EvaluationResult:
    """Run `forecaster` once per test day and compare with what happened.

    For each origin (00:00 UTC on each test day) the forecaster gets a copy of
    every row strictly before the origin and nothing else. It returns
    `horizon` values for origin+0h ... origin+(horizon-1)h.

    The evaluator controls what it hands over, but it can't stop a model that
    keeps its own copy of the full dataset from looking ahead. Models must
    build their inputs from `history` only, and be trained on data before the
    first origin.
    """
    check_hourly_utc(data.index)

    origins = test_origins(data.index, test_days, horizon)
    forecasts, actuals, kept, skipped = [], [], [], []

    for origin in origins:
        # Position of the origin row. Everything before it is history: iloc[:pos]
        # stops one row short of the origin, so the origin hour and everything
        # after it are never passed in.
        pos = data.index.get_loc(origin)
        history = data.iloc[:pos].copy()  # a copy, so a model can't alter the shared data

        actual = data[target].iloc[pos : pos + horizon].to_numpy(dtype=float)
        if np.isnan(actual).any():
            # Can't score a forecast against missing truth. Our data has no
            # gaps, but record it rather than silently dropping days.
            skipped.append(origin)
            continue

        forecast = np.asarray(forecaster(history), dtype=float)
        if forecast.shape != (horizon,):
            raise ValueError(f"forecaster returned shape {forecast.shape} at {origin}, expected ({horizon},)")
        if not np.isfinite(forecast).all():
            raise ValueError(f"forecaster returned NaN or inf at {origin}")

        forecasts.append(forecast)
        actuals.append(actual)
        kept.append(origin)

    columns = pd.RangeIndex(1, horizon + 1, name="horizon")
    index = pd.DatetimeIndex(kept, name="origin")
    return EvaluationResult(
        forecasts=pd.DataFrame(forecasts, index=index, columns=columns),
        actuals=pd.DataFrame(actuals, index=index, columns=columns),
        skipped_origins=skipped,
    )


def check_hourly_utc(idx: pd.Index) -> None:
    # The evaluator and the windowing code find "yesterday" and "the next 24
    # hours" by counting rows, which is only correct if every row is exactly
    # one UTC hour after the last.
    if not isinstance(idx, pd.DatetimeIndex) or idx.tz is None or str(idx.tz) != "UTC":
        raise ValueError("data must have a UTC DatetimeIndex")
    steps = idx.to_series().diff().dropna()
    if not (steps == pd.Timedelta(hours=1)).all():
        raise ValueError("data must be sorted hourly with no gaps or duplicates")
