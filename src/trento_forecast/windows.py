"""Turn one long hourly series into (input, answer) pairs a network can learn
from, and decide which pairs belong to training and which to validation.

Everything here works with row positions, not timestamps, so it relies on the
data having exactly one row per UTC hour. `time_split` checks that.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from trento_forecast.evaluation import check_hourly_utc
from trento_forecast.interface import HORIZON

INPUT_LEN = 168  # one week of hours: long enough to see several daily cycles and the current weather spell


def make_windows(
    values: np.ndarray,
    origin_positions: np.ndarray,
    input_len: int = INPUT_LEN,
    horizon: int = HORIZON,
    target_col: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Cut one (input, answer) pair per origin.

    For an origin at row p, the input is rows p-input_len ... p-1 (the past)
    and the answer is rows p ... p+horizon-1 (what the model must predict).
    This is the same "everything strictly before the origin" rule the
    evaluator uses, so a model sees the same kind of input in training as in
    the test.

    `values` is either one series, shape (n_rows,), or several columns side
    by side, shape (n_rows, k). With several columns the input carries all of
    them over the same 168 hours, but the answer is only the `target_col`
    column: humidity and pressure help predict temperature, but they aren't
    what we forecast.

    Returns X with shape (n_origins, input_len) for one series, or
    (n_origins, input_len, k) for several columns, and Y with shape
    (n_origins, horizon) either way.
    """
    values = np.asarray(values, dtype=float)
    origins = np.asarray(origin_positions, dtype=np.int64)
    if values.ndim not in (1, 2):
        raise ValueError(f"values must be one series or a (rows, columns) table, got shape {values.shape}")
    # Treat one series as a table with one column, so the rest of the code
    # has a single path; the extra axis is dropped again at the end so the
    # one-series callers (notebooks 03 and 04) get the shapes they always had.
    table = values[:, None] if values.ndim == 1 else values
    if not 0 <= target_col < table.shape[1]:
        raise ValueError(f"target_col {target_col} is out of range for {table.shape[1]} column(s)")
    if origins.size == 0:
        raise ValueError("no origins given")
    # A window that ran off either end would silently come out shorter, or
    # (with negative positions) wrap round to the end of the series.
    if origins.min() < input_len:
        raise ValueError(f"origin at row {origins.min()} has fewer than {input_len} rows of history")
    if origins.max() + horizon > len(table):
        raise ValueError(f"origin at row {origins.max()} has fewer than {horizon} rows of answer left")

    # One row of positions per origin, built by broadcasting: origin p plus
    # the offsets -168..-1 gives its input rows, p plus 0..23 its answer rows.
    # Indexing the table with that (n, 168) grid of row numbers keeps every
    # column, giving (n, 168, k): the same hours for each variable, so
    # position j means "168 - j hours before the origin" in all of them.
    X = table[origins[:, None] + np.arange(-input_len, 0)]
    Y = table[origins[:, None] + np.arange(horizon), target_col]

    # A missing value would turn the loss into NaN and wreck training, so
    # refuse rather than skip quietly. Our data has none. Only the target
    # column is checked in the answer rows, since the others never reach the
    # model from there.
    bad = np.isnan(X).any(axis=(1, 2)) | np.isnan(Y).any(axis=1)
    if bad.any():
        raise ValueError(f"{bad.sum()} windows contain NaN, first at origin row {origins[bad][0]}")
    if values.ndim == 1:
        X = X[:, :, 0]
    return X, Y


@dataclass
class Split:
    train: np.ndarray  # origin row positions, one per hour
    val: np.ndarray  # origin row positions, midnights only


def time_split(
    index: pd.DatetimeIndex,
    val_start: pd.Timestamp,
    test_start: pd.Timestamp,
    input_len: int = INPUT_LEN,
    horizon: int = HORIZON,
) -> Split:
    """Choose training and validation origins so each period is strictly
    after the one before it.

    The rule: a window may only be used in a period if its whole answer lies
    in that period. Training answers end before `val_start`, and validation
    answers end before `test_start`. Inputs may reach back into the previous
    period, because in real use those hours are already known.

    Training uses an origin at every hour (about 70,000 windows from eight
    years) so the network sees every time of day. Validation uses midnight
    origins only, because that's what the test year is scored on.
    """
    check_hourly_utc(index)
    if not val_start < test_start:
        raise ValueError(f"val_start {val_start} must come before test_start {test_start}")

    pos = np.arange(len(index))
    last_answer = index + pd.Timedelta(hours=horizon - 1)  # timestamp of each origin's final answer hour
    has_history = pos >= input_len
    has_answer = pos + horizon <= len(index)

    train = has_history & has_answer & (last_answer < val_start)
    val = (
        has_history & has_answer
        & (index >= val_start) & (last_answer < test_start)
        & (index.hour == 0)
    )
    if not train.any() or not val.any():
        raise ValueError(f"empty split: {train.sum()} training and {val.sum()} validation origins")
    return Split(train=pos[train], val=pos[val])


@dataclass
class Fold:
    val_start: pd.Timestamp
    val_end: pd.Timestamp  # first hour after this fold's validation year
    split: Split


def yearly_folds(
    index: pd.DatetimeIndex,
    test_start: pd.Timestamp,
    n_folds: int = 3,
    input_len: int = INPUT_LEN,
    horizon: int = HORIZON,
) -> list[Fold]:
    """Rolling-origin validation over the last `n_folds` years before the
    test year, oldest first.

    Fold k validates on one year and trains on everything before it, so the
    cut-off between training and validation moves forward a year at a time.
    This is the standard way to check a forecasting choice on more than one
    period without ever training on the future. The last fold is exactly
    time_split(index, test_start - 1 year, test_start), our usual setup, so
    its model is the one that goes on to the test year.

    Hours after a fold's validation year are simply unused by that fold.
    (Not to be confused with rolling_origin_evaluate in evaluation.py, which
    moves the forecast start across one period with a fixed model.)
    """
    if n_folds < 1:
        raise ValueError(f"n_folds must be at least 1, got {n_folds}")
    folds = []
    for k in range(n_folds, 0, -1):
        # Calendar years rather than 8,760 hours, so every fold starts on the
        # same date (1 November) even across leap years.
        val_start = test_start - pd.DateOffset(years=k)
        val_end = val_start + pd.DateOffset(years=1)
        folds.append(Fold(val_start, val_end, time_split(index, val_start, val_end, input_len, horizon)))
    return folds
