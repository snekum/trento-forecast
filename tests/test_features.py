import numpy as np
import pandas as pd
import pytest

from trento_forecast.features import CALENDAR_FEATURES, InputSpec, calendar_features
from trento_forecast.scaling import Standardizer
from trento_forecast.windows import make_windows


def utc(*stamps: str) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(stamps, tz="UTC")


def test_shape_and_every_pair_lies_on_the_circle():
    times = pd.date_range("2023-01-01", "2024-12-31 23:00", freq="h", tz="UTC")
    f = calendar_features(times)
    assert f.shape == (len(times), len(CALENDAR_FEATURES))
    np.testing.assert_allclose(f[:, 0] ** 2 + f[:, 1] ** 2, 1)
    np.testing.assert_allclose(f[:, 2] ** 2 + f[:, 3] ** 2, 1)


def test_hour_positions():
    # A quarter of the way round at 06:00, half at 12:00, three quarters at 18:00.
    f = calendar_features(utc("2025-03-10 00:00", "2025-03-10 06:00",
                              "2025-03-10 12:00", "2025-03-10 18:00"))
    np.testing.assert_allclose(f[:, :2], [[0, 1], [1, 0], [0, -1], [-1, 0]], atol=1e-12)


def test_sine_alone_would_mix_up_hours():
    # The reason we keep both numbers: 03:00 and 09:00 share a sine.
    f = calendar_features(utc("2025-03-10 03:00", "2025-03-10 09:00"))
    assert f[0, 0] == pytest.approx(f[1, 0])
    assert f[0, 1] != pytest.approx(f[1, 1])


def test_end_of_the_circle_meets_the_start():
    def gap(a, b):
        return np.linalg.norm(a - b)

    f = calendar_features(utc("2024-12-31 23:00", "2025-01-01 00:00", "2025-01-01 01:00",
                              "2025-01-02 00:00"))
    hour = f[:, :2]
    # 23:00 to 00:00 is as far as 00:00 to 01:00. A plain 0-23 number would
    # put the first pair 23 apart and the second 1 apart.
    assert gap(hour[0], hour[1]) == pytest.approx(gap(hour[1], hour[2]))

    # 31 December is one day-step from 1 January, after a leap year (2024)
    # and after an ordinary one (2025), measured against that year's step.
    for year in (2024, 2025):
        d = calendar_features(utc(f"{year}-12-30", f"{year}-12-31", f"{year + 1}-01-01"))[:, 2:]
        assert gap(d[1], d[2]) == pytest.approx(gap(d[0], d[1]))


def test_new_year_and_midsummer():
    f = calendar_features(utc("2025-01-01 00:00", "2025-07-02 12:00"))
    np.testing.assert_allclose(f[0, 2:], [0, 1], atol=1e-12)  # 1 January: start of the circle
    assert f[1, 3] < -0.999  # 2 July (day 183): half way round, opposite 1 January


def test_refuses_timestamps_not_in_utc():
    with pytest.raises(ValueError, match="UTC"):
        calendar_features(pd.DatetimeIndex(["2025-01-01 00:00"]))  # no timezone
    with pytest.raises(ValueError, match="UTC"):
        calendar_features(pd.DatetimeIndex(["2025-01-01 00:00"], tz="Europe/Rome"))


# --- InputSpec ----------------------------------------------------------------

COLS = ("temperature_2m", "relative_humidity_2m", "surface_pressure")


def coded_frame(n_rows: int = 1000) -> pd.DataFrame:
    # Column c holds row + 10000 * c, so every number says which row and which
    # column it came from (20500 is row 500 of pressure).
    rows = np.arange(n_rows, dtype=float)
    index = pd.date_range("2024-01-01", periods=n_rows, freq="h", tz="UTC", name="time")
    return pd.DataFrame({c: rows + 10_000 * i for i, c in enumerate(COLS)}, index=index)


def identity_spec(calendar: bool, columns=COLS) -> InputSpec:
    # mean 0, std 1: scaling leaves the coded numbers readable.
    return InputSpec(columns=tuple(columns), scalers={c: Standardizer(0.0, 1.0) for c in columns},
                     calendar=calendar)


def test_layout_is_hour_by_hour_then_calendar():
    frame = coded_frame()
    spec = identity_spec(calendar=True)
    X = spec.inputs(frame, [168, 500])

    assert spec.n_inputs == 168 * 3 + 4
    assert X.shape == (2, spec.n_inputs)
    for i, p in enumerate([168, 500]):
        # Oldest hour first, its three columns side by side ...
        np.testing.assert_array_equal(X[i, 0:3], [p - 168, p - 168 + 10_000, p - 168 + 20_000])
        # ... and the hour before the origin in slots 501-503.
        np.testing.assert_array_equal(X[i, 501:504], [p - 1, p - 1 + 10_000, p - 1 + 20_000])
        # Then the calendar for the origin itself, not for the last input hour.
        np.testing.assert_array_equal(X[i, 504:], calendar_features(frame.index[[p]])[0])


def test_each_column_uses_its_own_scaler():
    frame = coded_frame()
    scalers = {COLS[0]: Standardizer(100.0, 2.0), COLS[1]: Standardizer(10_000.0, 1.0),
               COLS[2]: Standardizer(0.0, 10.0)}
    spec = InputSpec(columns=COLS, scalers=scalers, calendar=False)
    X = spec.inputs(frame, [500])
    # Last input hour is row 499: (499 - 100) / 2, (10499 - 10000) / 1, 20499 / 10.
    np.testing.assert_allclose(X[0, -3:], [199.5, 499.0, 2049.9])


def test_history_alone_gives_the_same_input_as_the_full_table():
    # Training cuts origin p from the whole table. Forecasting only has the
    # rows before p, so p = len(history) and row p doesn't exist. Both must
    # give the network exactly the same numbers, calendar included, or the
    # model is served something other than what it was trained on.
    frame = coded_frame()
    spec = identity_spec(calendar=True)
    for p in (168, 500, 1000):
        from_table = spec.inputs(frame, [p]) if p < len(frame) else None
        from_history = spec.inputs(frame.iloc[:p], [p])
        recent_only = spec.inputs(frame.iloc[p - 168:p], [168])  # just the last week
        np.testing.assert_array_equal(from_history, recent_only)
        if from_table is not None:
            np.testing.assert_array_equal(from_table, from_history)


def test_temperature_only_matches_the_stage_2_pipeline():
    # Input set A must be exactly what notebooks 03 and 04 trained on, or the
    # comparison between input sets would also be a comparison of pipelines.
    frame = coded_frame()
    frame[COLS[0]] = np.sin(np.arange(len(frame)) / 5) * 10 + 14
    train = frame.iloc[:600]
    spec = InputSpec.fit(train, [COLS[0]], calendar=False)

    scaler = Standardizer.fit(train[COLS[0]].to_numpy())
    X_old, Y_old = make_windows(scaler.transform(frame[COLS[0]].to_numpy()), [200, 700])
    np.testing.assert_array_equal(spec.inputs(frame, [200, 700]), X_old)
    np.testing.assert_array_equal(spec.targets(frame, [200, 700]), Y_old)


def test_scalers_come_from_the_training_frame_only():
    frame = coded_frame()
    spec = InputSpec.fit(frame.iloc[:500], COLS, calendar=True)
    assert spec.scalers[COLS[2]].mean == pytest.approx(20_249.5)  # rows 0..499 of pressure
    assert spec.target_scaler is spec.scalers[COLS[0]]


def test_targets_are_scaled_temperature_only():
    frame = coded_frame()
    spec = InputSpec(columns=COLS, scalers={COLS[0]: Standardizer(100.0, 2.0),
                                            COLS[1]: Standardizer(0.0, 1.0),
                                            COLS[2]: Standardizer(0.0, 1.0)}, calendar=True)
    Y = spec.targets(frame, [500])
    assert Y.shape == (1, 24)
    np.testing.assert_allclose(Y[0, [0, -1]], [(500 - 100) / 2, (523 - 100) / 2])


def test_refuses_a_window_with_a_missing_hour():
    frame = coded_frame().drop(pd.Timestamp("2024-01-15 00:00", tz="UTC"))  # row 336
    spec = identity_spec(calendar=False)
    with pytest.raises(ValueError, match="missing hours"):
        spec.inputs(frame, [400])  # its week includes the dropped hour
    spec.inputs(frame, [200])  # this week ends before it


def test_spec_rules():
    with pytest.raises(ValueError, match="target"):
        identity_spec(calendar=False, columns=COLS[1:])
    with pytest.raises(ValueError, match="twice"):
        identity_spec(calendar=False, columns=(COLS[0], COLS[0]))
    with pytest.raises(ValueError, match="no scaler"):
        InputSpec(columns=COLS, scalers={COLS[0]: Standardizer(0.0, 1.0)}, calendar=False)


def test_round_trip_through_plain_data():
    spec = InputSpec.fit(coded_frame(), COLS, calendar=True)
    d = spec.to_dict()
    assert d["columns"] == list(COLS) and d["calendar"] is True
    assert InputSpec.from_dict(d) == spec
