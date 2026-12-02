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
) -> tuple[np.ndarray, np.ndarray]:
    """Cut one (input, answer) pair per origin.

    For an origin at row p, the input is rows p-input_len ... p-1 (the past)
    and the answer is rows p ... p+horizon-1 (what the model must predict).
    This is the same "everything strictly before the origin" rule the
    evaluator uses, so a model sees the same kind of input in training as in
    the test.

    Returns X with shape (n_origins, input_len) and Y with shape
    (n_origins, horizon).
    """
    values = np.asarray(values, dtype=float)
    origins = np.asarray(origin_positions, dtype=np.int64)
    if values.ndim != 1:
        raise ValueError(f"values must be one series, got shape {values.shape}")
    if origins.size == 0:
        raise ValueError("no origins given")
    # A window that ran off either end would silently come out shorter, or
    # (with negative positions) wrap round to the end of the series.
    if origins.min() < input_len:
        raise ValueError(f"origin at row {origins.min()} has fewer than {input_len} rows of history")
    if origins.max() + horizon > len(values):
        raise ValueError(f"origin at row {origins.max()} has fewer than {horizon} rows of answer left")

    # One row of positions per origin, built by broadcasting: origin p plus
    # the offsets -168..-1 gives its input rows, p plus 0..23 its answer rows.
    X = values[origins[:, None] + np.arange(-input_len, 0)]
    Y = values[origins[:, None] + np.arange(horizon)]

    # A missing value would turn the loss into NaN and wreck training, so
    # refuse rather than skip quietly. Our data has none.
    bad = np.isnan(X).any(axis=1) | np.isnan(Y).any(axis=1)
    if bad.any():
        raise ValueError(f"{bad.sum()} windows contain NaN, first at origin row {origins[bad][0]}")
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
