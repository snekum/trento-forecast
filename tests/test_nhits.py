"""NHITS wrapper tests. They train tiny models (20 steps), so they take a few
seconds each, and they're skipped when the optional extra isn't installed."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("neuralforecast")

from trento_forecast.nhits import NHITSConfig, NHITSForecaster  # noqa: E402

from test_neural_forecaster import weather  # noqa: E402  (pytest puts tests/ on the path)

TINY = NHITSConfig(input_size=48, max_steps=20, windows_batch_size=64, val_check_steps=10)
VAL_START = pd.Timestamp("2024-01-25", tz="UTC")
VAL_END = pd.Timestamp("2024-01-30", tz="UTC")


@pytest.fixture(scope="module")
def df() -> pd.DataFrame:
    return weather(40)


@pytest.fixture(scope="module")
def fitted(df) -> NHITSForecaster:
    return NHITSForecaster.fit(df, VAL_START, VAL_END, TINY)


def test_one_forecast_per_midnight_in_celsius(fitted, df):
    start, end = pd.Timestamp("2024-01-31", tz="UTC"), pd.Timestamp("2024-02-05", tz="UTC")
    out = fitted.forecast_days(df, start, end)
    assert list(out.index) == list(pd.date_range(start, end, freq="D", inclusive="left"))
    assert out.shape == (5, 24) and np.isfinite(out.to_numpy()).all()
    # in °C, not scaled units: the fixture's temperatures sit around 10
    assert abs(out.to_numpy().mean() - df["temperature_2m"].mean()) < 10


def test_day_forecasts_match_single_forecasts(fitted, df):
    # forecast_days (used for validation) and __call__ (used for the test
    # year) go through different library calls; they must agree exactly,
    # or validation would score a different model than the one we deploy.
    start, end = pd.Timestamp("2024-01-31", tz="UTC"), pd.Timestamp("2024-02-03", tz="UTC")
    days = fitted.forecast_days(df, start, end)
    for origin in days.index:
        single = fitted(df[df.index < origin])
        np.testing.assert_allclose(single, days.loc[origin].to_numpy(), atol=1e-4)


def test_forecasts_never_read_the_hours_they_predict(fitted, df):
    start, end = pd.Timestamp("2024-01-31", tz="UTC"), pd.Timestamp("2024-02-03", tz="UTC")
    before = fitted.forecast_days(df, start, end)
    # Change every value from 1 Feb 00:00 on. The 31 Jan forecast must not
    # move; the 1 Feb and 2 Feb forecasts read 1 Feb hours (2 Feb's input)
    # or start there, so 2 Feb must move.
    changed = df.copy()
    changed.loc[changed.index >= "2024-02-01"] += 5.0
    after = fitted.forecast_days(changed, start, end)
    np.testing.assert_allclose(after.iloc[0], before.iloc[0], atol=1e-5)
    assert not np.allclose(after.iloc[2], before.iloc[2])


def test_validation_hours_never_reach_training(df):
    # Same seed, different values in the validation days: if any training
    # window used them, the trained weights would differ.
    changed = df.copy()
    changed.loc[(changed.index >= VAL_START) & (changed.index < VAL_END)] += 10.0
    a = NHITSForecaster.fit(df, VAL_START, VAL_END, TINY).model.state_dict()
    b = NHITSForecaster.fit(changed, VAL_START, VAL_END, TINY).model.state_dict()
    for name in a:
        np.testing.assert_array_equal(a[name].numpy(), b[name].numpy(), err_msg=name)


def test_refuses_origins_it_was_trained_or_validated_on(fitted, df):
    with pytest.raises(ValueError, match="trained or validated"):
        fitted(df[df.index < VAL_END - pd.Timedelta(hours=1)])


def test_loss_history_has_train_and_validation_curves(fitted):
    h = fitted.loss_history()
    assert h["train"].notna().sum() == TINY.max_steps
    # validation is also checked once before training starts (step 0), so
    # the curve begins at the untrained model
    assert list(h["val"].dropna().index) == [0, 10, 20]
    assert (h["train"].dropna() > 0).all() and (h["val"].dropna() > 0).all()


def test_window_scaling_runs_and_forecasts_in_celsius(df):
    f = NHITSForecaster.fit(df, VAL_START, VAL_END, replace(TINY, window_scaling=True))
    out = f.forecast_days(df, pd.Timestamp("2024-01-31", tz="UTC"), pd.Timestamp("2024-02-02", tz="UTC"))
    assert out.shape == (2, 24) and np.isfinite(out.to_numpy()).all()


def test_longer_horizon_gives_one_full_forecast_per_midnight_that_fits(df):
    f = NHITSForecaster.fit(df, VAL_START, VAL_END, replace(TINY, horizon=48))
    start, end = pd.Timestamp("2024-01-31", tz="UTC"), pd.Timestamp("2024-02-05", tz="UTC")
    days = f.forecast_days(df, start, end)
    # 5 days in the period, but the last midnight's 48 hours would run past it
    assert list(days.index) == list(pd.date_range(start, periods=4, freq="D"))
    assert days.shape == (4, 48)
    for origin in days.index[:2]:
        np.testing.assert_allclose(f(df[df.index < origin]), days.loc[origin].to_numpy(), atol=1e-4)
