"""Two baselines that need no training. A real model is only worth having if
it beats them, so they set the bar for everything later."""

import numpy as np
import pandas as pd

from trento_forecast.interface import HORIZON, TARGET


def persistence(history: pd.DataFrame) -> np.ndarray:
    """Tomorrow will be exactly like right now: repeat the last observed value."""
    last_value = history[TARGET].iloc[-1]
    return np.full(HORIZON, last_value, dtype=float)


def seasonal_naive(history: pd.DataFrame) -> np.ndarray:
    """Tomorrow will be exactly like yesterday: copy the last 24 hours in order.

    With origins at 00:00 UTC, the last 24 rows of history are yesterday's
    00:00 to 23:00, so each forecast hour gets the value from the same hour
    one day earlier.
    """
    last_day = history[TARGET].iloc[-HORIZON:]

    # "The last 24 rows" only means "the same hours yesterday" if there are no
    # gaps. Our data has none, but a gap here would silently shift every hour,
    # so check the 24 timestamps really are 24 consecutive hours.
    if len(last_day) < HORIZON:
        raise ValueError(f"seasonal_naive needs at least {HORIZON} hours of history, got {len(last_day)}")
    span = last_day.index[-1] - last_day.index[0]
    if span != pd.Timedelta(hours=HORIZON - 1):
        raise ValueError(f"last {HORIZON} rows of history span {span}, expected {HORIZON - 1} hours (gap in data?)")

    return last_day.to_numpy(dtype=float)


# Weight on the shift at each horizon: 1 at horizon 1, falling in a straight
# line to 0 at horizon 24. Fixed by design, not tuned.
_FADE = np.linspace(1.0, 0.0, HORIZON)


def shifted_seasonal_naive(history: pd.DataFrame) -> np.ndarray:
    """Yesterday's shape, moved up or down by how much warmer or colder it is
    now than 24 hours ago, with that adjustment fading out over the day.

    Persistence knows the current level but not the daily shape; seasonal
    naive knows the shape but its level is 24 hours old. This uses both.

    Why it fades: on the two years before the test year (2023-11 to 2025-10,
    all the pre-test data we had in stage 1), the change over the last 24 hours
    did not carry on into the next 24 (correlation -0.18; it tends to partly
    reverse). A full shift at every horizon scored MAE 1.73 there, worse than
    plain seasonal naive (1.63). Fading it scored 1.42.
    """
    yesterday = seasonal_naive(history)  # reuses the gap check
    x = history[TARGET]
    if len(x) < HORIZON + 1:
        raise ValueError(f"shifted_seasonal_naive needs at least {HORIZON + 1} hours of history")
    # Latest reading minus the reading 24 hours before it (both 23:00 UTC for
    # midnight origins). Positive means it's warmer now than at this time yesterday.
    shift = x.iloc[-1] - x.iloc[-HORIZON - 1]
    return yesterday + _FADE * shift


class Climatology:
    """The long-run average temperature for each hour and time of year.

    Ignores recent weather completely, so it shows how much a forecast gains
    from knowing the current weather rather than just the calendar.

    It has to be built ("fitted") from training data before evaluation, like
    any trained model: Climatology(data_before_test_year).
    """

    def __init__(self, train: pd.DataFrame, window_days: int = 31):
        t = train[TARGET]
        # Mean for every (day of year, UTC hour): a 366 x 24 table. With two
        # training years each cell averages only about two values, so it's
        # very noisy on its own.
        table = t.groupby([t.index.day_of_year, t.index.hour]).mean().unstack()
        table = table.reindex(range(1, 367))

        # Smooth each hour over a 31-day window centred on the day (about 62
        # values per cell). The table wraps around so 1 January borrows from
        # late December. 31 days is a fixed choice, not tuned: narrow enough to
        # follow the fast autumn drop (about 5 °C a month), wide enough to
        # average out individual weather spells.
        half = window_days // 2
        padded = pd.concat([table.iloc[-half:], table, table.iloc[:half]])
        smoothed = padded.rolling(window_days, center=True, min_periods=1).mean()
        self.table = smoothed.iloc[half:-half].to_numpy()  # row = day of year - 1, column = hour
        self.train_end = t.index.max()

    def __call__(self, history: pd.DataFrame) -> np.ndarray:
        origin = history.index[-1] + pd.Timedelta(hours=1)
        # Guard against the easy mistake of building it from data that
        # includes the period being forecast.
        if origin <= self.train_end:
            raise ValueError(f"climatology was built from data up to {self.train_end}, "
                             f"so it can't fairly forecast from {origin}")
        targets = pd.date_range(origin, periods=HORIZON, freq="h")
        return self.table[targets.day_of_year - 1, targets.hour]
