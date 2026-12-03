import numpy as np
import pandas as pd
import pytest

from trento_forecast.windows import make_windows, time_split, yearly_folds


def hourly_index(days: int, start: str = "2024-01-01") -> pd.DatetimeIndex:
    return pd.date_range(start, periods=days * 24, freq="h", tz="UTC", name="time")


# --- make_windows -----------------------------------------------------------

def test_windows_line_up_with_their_origin():
    # When every value equals its own row position, each number in X and Y
    # says exactly which row it came from, so off-by-one errors show up.
    values = np.arange(1000, dtype=float)
    X, Y = make_windows(values, [168, 500, 976])

    assert X.shape == (3, 168) and Y.shape == (3, 24)
    for i, p in enumerate([168, 500, 976]):
        assert X[i, 0] == p - 168  # oldest input hour
        assert X[i, -1] == p - 1  # newest input: the hour just before the origin
        assert Y[i, 0] == p  # first answer: the origin hour itself (horizon 1)
        assert Y[i, -1] == p + 23  # last answer: horizon 24


def test_windows_refuse_to_run_off_either_end():
    values = np.arange(1000, dtype=float)
    with pytest.raises(ValueError, match="history"):
        make_windows(values, [167])
    with pytest.raises(ValueError, match="answer"):
        make_windows(values, [977])  # needs rows 977..1000, but the last row is 999


def test_windows_refuse_nan_only_inside_a_window():
    values = np.arange(1000, dtype=float)
    values[600] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        make_windows(values, [700])  # row 600 is in this window's input
    with pytest.raises(ValueError, match="NaN"):
        make_windows(values, [590])  # ... and in this one's answer
    make_windows(values, [300, 800])  # neither window touches row 600


def several_columns(n_rows: int = 1000) -> np.ndarray:
    # Column c holds row + 10000 * c, so every number says both which row and
    # which column it came from: 20500 is row 500 of column 2.
    rows = np.arange(n_rows, dtype=float)
    return np.stack([rows, rows + 10_000, rows + 20_000], axis=1)


def test_several_columns_share_the_same_hours():
    X, Y = make_windows(several_columns(), [168, 500, 976])

    assert X.shape == (3, 168, 3) and Y.shape == (3, 24)
    for i, p in enumerate([168, 500, 976]):
        for c in range(3):
            # Position j is the same hour in every column. If the columns got
            # shifted against each other, humidity from one hour would sit
            # next to temperature from another and nothing would complain.
            assert X[i, 0, c] == p - 168 + 10_000 * c
            assert X[i, -1, c] == p - 1 + 10_000 * c
        # The answer is the target column only (column 0 by default).
        assert Y[i, 0] == p and Y[i, -1] == p + 23


def test_target_column_can_be_chosen():
    _, Y = make_windows(several_columns(), [500], target_col=2)
    assert Y[0, 0] == 20_500 and Y[0, -1] == 20_523
    with pytest.raises(ValueError, match="target_col"):
        make_windows(several_columns(), [500], target_col=3)
    with pytest.raises(ValueError, match="target_col"):
        make_windows(np.arange(1000, dtype=float), [500], target_col=1)


def test_one_column_table_matches_one_series():
    # The one-series path the earlier notebooks use must give the same numbers
    # as the table path, just without the column axis.
    values = np.arange(1000, dtype=float)
    X1, Y1 = make_windows(values, [168, 500])
    X2, Y2 = make_windows(values[:, None], [168, 500])
    assert X2.shape == (2, 168, 1)
    np.testing.assert_array_equal(X1, X2[:, :, 0])
    np.testing.assert_array_equal(Y1, Y2)


def test_nan_in_other_columns_counts_only_in_the_input():
    values = several_columns()
    values[600, 1] = np.nan  # a missing humidity reading, say
    with pytest.raises(ValueError, match="NaN"):
        make_windows(values, [700])  # row 600 is in the input, where the model reads it
    # Here row 600 is in the answer rows, where only temperature is used, so
    # the window is fine.
    make_windows(values, [590])


# --- time_split -------------------------------------------------------------

def test_no_answer_crosses_into_the_next_period():
    index = hourly_index(40)
    val_start, test_start = index[20 * 24], index[30 * 24]
    split = time_split(index, val_start, test_start)

    train_last_answer = index[split.train + 23]
    val_last_answer = index[split.val + 23]
    assert train_last_answer.max() < val_start
    assert val_last_answer.max() < test_start
    assert index[split.val].min() >= val_start


def test_train_uses_every_hour_and_reaches_right_up_to_validation():
    index = hourly_index(40)
    val_start, test_start = index[20 * 24], index[30 * 24]
    split = time_split(index, val_start, test_start)

    # Every hour from the first with a full week of history ...
    assert split.train[0] == 168
    assert (np.diff(split.train) == 1).all()
    # ... up to the last origin whose answer ends exactly one hour before
    # validation starts. The rule shouldn't throw away more than it must.
    assert index[split.train[-1] + 23] == val_start - pd.Timedelta(hours=1)
    assert len(split.train) == 20 * 24 - 24 - 168 + 1


def test_validation_is_one_midnight_origin_per_day():
    index = hourly_index(40)
    val_start, test_start = index[20 * 24], index[30 * 24]
    split = time_split(index, val_start, test_start)

    origins = index[split.val]
    assert (origins.hour == 0).all()
    assert len(origins) == 10  # days 20 to 29; day 29's answer ends at 23:00, before the test


def test_split_refuses_gaps_and_wrong_order():
    index = hourly_index(40)
    with pytest.raises(ValueError, match="gaps"):
        time_split(index.delete(300), index[20 * 24], index[30 * 24])
    with pytest.raises(ValueError, match="before"):
        time_split(index, index[30 * 24], index[20 * 24])


# --- yearly_folds -----------------------------------------------------------

def years_of_hours() -> tuple[pd.DatetimeIndex, pd.Timestamp]:
    # Four Nov-Oct years plus a test year, crossing the 2024 leap day.
    index = pd.date_range("2020-11-01", "2025-10-31 23:00", freq="h", tz="UTC", name="time")
    return index, pd.Timestamp("2024-11-01", tz="UTC")


def test_folds_are_consecutive_years_just_before_the_test_year():
    index, test_start = years_of_hours()
    folds = yearly_folds(index, test_start, n_folds=3)

    starts = [f.val_start for f in folds]
    assert starts == [pd.Timestamp(f"{y}-11-01", tz="UTC") for y in (2021, 2022, 2023)]
    for earlier, later in zip(folds, folds[1:]):
        assert earlier.val_end == later.val_start
    assert folds[-1].val_end == test_start


def test_each_fold_trains_only_on_the_past_and_validates_inside_its_year():
    index, test_start = years_of_hours()
    for fold in yearly_folds(index, test_start, n_folds=3):
        assert index[fold.split.train + 23].max() < fold.val_start
        val_origins = index[fold.split.val]
        assert val_origins.min() == fold.val_start
        assert index[fold.split.val + 23].max() < fold.val_end
        # one midnight per day: 365 days, or 366 for the year with 29 Feb 2024
        assert len(val_origins) == (fold.val_end - fold.val_start).days


def test_training_grows_by_a_year_per_fold():
    index, test_start = years_of_hours()
    folds = yearly_folds(index, test_start, n_folds=3)
    for earlier, later in zip(folds, folds[1:]):
        added = len(later.split.train) - len(earlier.split.train)
        assert added == (later.val_start - earlier.val_start) / pd.Timedelta(hours=1)


def test_last_fold_is_the_usual_split():
    index, test_start = years_of_hours()
    last = yearly_folds(index, test_start, n_folds=3)[-1]
    usual = time_split(index, test_start - pd.DateOffset(years=1), test_start)
    np.testing.assert_array_equal(last.split.train, usual.train)
    np.testing.assert_array_equal(last.split.val, usual.val)


def test_folds_refuse_a_nonsense_count_or_too_little_history():
    index, test_start = years_of_hours()
    with pytest.raises(ValueError, match="at least 1"):
        yearly_folds(index, test_start, n_folds=0)
    with pytest.raises(ValueError, match="empty split"):
        yearly_folds(index, test_start, n_folds=4)  # fold 1 would have no training year
