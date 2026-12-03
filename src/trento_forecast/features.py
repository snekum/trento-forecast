"""Everything that turns raw hourly columns into the flat list of numbers a
network reads: calendar numbers for the origin, and `InputSpec`, the one
recipe both training and forecasting use to build inputs.

Calendar: hour of day and day of year both go round in a circle. 23:00 is
an hour from 00:00, and 31 December is a day from 1 January, but as plain
numbers they'd sit 23 and 364 apart. Placing each on a circle (angle = 2π ×
fraction of the way round) and giving the network the point's two
coordinates, sine and cosine, keeps neighbours close. Both coordinates are
needed: sine alone gives 03:00 and 09:00 the same value (0.71), and only
cosine tells them apart.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from trento_forecast.interface import HORIZON, TARGET
from trento_forecast.scaling import Standardizer
from trento_forecast.windows import INPUT_LEN, make_windows

CALENDAR_FEATURES = ("hour_sin", "hour_cos", "doy_sin", "doy_cos")


def calendar_features(origins) -> np.ndarray:
    """Four numbers per origin: sine and cosine of the hour of day, then of
    the day of year. Shape (n_origins, 4), in the order of CALENDAR_FEATURES.

    Computed from the origin, the first forecast hour, and once per forecast
    rather than once per input hour. The 168 input hours always sit at the
    same distance before the origin, so the origin's time already says what
    time each of them was.

    The values are between -1 and 1 already, so they need no scaler.
    """
    times = pd.DatetimeIndex(origins)
    # Hours are counted in UTC like the rest of the project. A naive or
    # local-time index would put "hour 0" somewhere else, and the network
    # would quietly learn a different clock from the one used to forecast.
    if times.tz is None or str(times.tz) != "UTC":
        raise ValueError(f"origins must be UTC timestamps, got timezone {times.tz}")

    hour_angle = 2 * np.pi * times.hour.to_numpy() / 24
    # Day 1 (1 January) maps to angle 0, so the start of the year sits at
    # sin 0, cos 1, like midnight does for the hour. Dividing by each year's
    # own length (365 or 366) makes every year go exactly once round, so
    # 31 December is always one day-step from 1 January. Dividing by an
    # average 365.25 instead left a gap of 1.25 day-steps in ordinary years
    # and 0.25 in leap years. The cost is that a date in a leap year sits
    # under a day's worth of angle from the same date in other years.
    days_in_year = np.where(times.is_leap_year, 366, 365)
    doy_angle = 2 * np.pi * (times.day_of_year.to_numpy() - 1) / days_in_year

    return np.column_stack([
        np.sin(hour_angle), np.cos(hour_angle),
        np.sin(doy_angle), np.cos(doy_angle),
    ])


@dataclass(frozen=True)
class InputSpec:
    """The recipe for a model's input: which columns, how each is scaled,
    and whether the calendar numbers are added.

    Training and forecasting both build inputs through `inputs()`, and the
    spec is saved in the checkpoint. That's the guard against training-serving
    skew: if the two paths each had their own copy of "scale, cut, flatten",
    a change to one (a column order, a scaler) would make the model quietly
    read the wrong number in some slot, and nothing would raise an error.
    """

    columns: tuple[str, ...]  # input variables, in the order they're laid out in each hour
    scalers: dict[str, Standardizer]  # one per column, fitted on the training years
    calendar: bool  # add the 4 calendar numbers for the origin
    input_len: int = INPUT_LEN

    def __post_init__(self):
        # Every input set we compare keeps past temperature, and the target's
        # scaler is needed anyway to scale answers and turn forecasts back
        # into °C, so we require it rather than storing it separately.
        if TARGET not in self.columns:
            raise ValueError(f"the target {TARGET!r} must be one of the input columns")
        if len(set(self.columns)) != len(self.columns):
            raise ValueError(f"a column is listed twice: {self.columns}")
        missing = set(self.columns) - set(self.scalers)
        if missing:
            raise ValueError(f"no scaler for {sorted(missing)}")

    @classmethod
    def fit(cls, train_frame: pd.DataFrame, columns, calendar: bool,
            input_len: int = INPUT_LEN) -> "InputSpec":
        """Fit one scaler per column on `train_frame`, which must hold the
        training period only. Each variable gets its own mean and spread:
        pressure sits near 994 hPa with a spread of 7, humidity near 73%
        with a spread of 16, and one shared scaler would leave the pressure
        slots far from 0 and squeeze the others."""
        columns = tuple(columns)
        scalers = {c: Standardizer.fit(train_frame[c].to_numpy()) for c in columns}
        return cls(columns=columns, scalers=scalers, calendar=calendar, input_len=input_len)

    @classmethod
    def temperature_only(cls, scaler: Standardizer, input_len: int = INPUT_LEN) -> "InputSpec":
        """The stage 2 setup, input set A: last week's temperatures, one
        scaler, no calendar. Lets stage 2 code that passes a single scaler
        keep working, and old checkpoints load as what they were."""
        return cls(columns=(TARGET,), scalers={TARGET: scaler}, calendar=False, input_len=input_len)

    @property
    def target_scaler(self) -> Standardizer:
        return self.scalers[TARGET]

    @property
    def n_inputs(self) -> int:
        """How many numbers one forecast's input has: 168 per column, plus 4
        if the calendar is on. The first network layer needs this size."""
        return self.input_len * len(self.columns) + (len(CALENDAR_FEATURES) if self.calendar else 0)

    def inputs(self, frame: pd.DataFrame, origin_positions) -> np.ndarray:
        """Scaled, flattened inputs, shape (n_origins, n_inputs).

        An origin at row p uses rows p-168 ... p-1 only. Row p itself doesn't
        have to exist, which is what lets forecasting call this with the
        history alone and p = len(history).

        Layout of one row, hour by hour, columns in `self.columns` order:
            [col0 at t-168, col1 at t-168, ..., col0 at t-1, col1 at t-1, ...,
             hour_sin, hour_cos, doy_sin, doy_cos]
        Any fixed order would do for a fully connected layer, since each slot
        gets its own weight. It only has to be the same every time, which is
        why this is the only place it's written down.
        """
        origins = np.asarray(origin_positions, dtype=np.int64)
        index = frame.index
        # Same check the forecaster did before: the network learned "slot j is
        # 168 - j hours before the origin", so a missing hour inside a window
        # would shift every slot before it without any error. With a sorted,
        # duplicate-free index, a window with no gap spans exactly 167 hours.
        if not (index.is_monotonic_increasing and index.is_unique):
            raise ValueError("index must be sorted with no repeated timestamps")
        if origins.size and origins.min() >= self.input_len:
            span = index[origins - 1] - index[origins - self.input_len]
            gappy = span != pd.Timedelta(hours=self.input_len - 1)
            if gappy.any():
                raise ValueError(f"{gappy.sum()} input windows have missing hours, "
                                 f"first ending at {index[origins[gappy][0] - 1]}")

        table = np.column_stack([self.scalers[c].transform(frame[c].to_numpy()) for c in self.columns])
        # horizon=0: cut the inputs only. The answer rows may not exist yet,
        # and reusing make_windows keeps one definition of "the 168 rows
        # before the origin" for the whole project.
        X, _ = make_windows(table, origins, input_len=self.input_len, horizon=0)
        X = X.reshape(len(origins), -1)  # (n, 168, k) -> (n, 168*k), hour by hour
        if not self.calendar:
            return X
        # The origin's time, from the last input hour rather than from row p,
        # so the same code works when row p doesn't exist (forecasting).
        origin_times = index[origins - 1] + pd.Timedelta(hours=1)
        return np.hstack([X, calendar_features(origin_times)])

    def targets(self, frame: pd.DataFrame, origin_positions, horizon: int = HORIZON) -> np.ndarray:
        """Scaled answers, shape (n_origins, horizon): the target column at
        rows p ... p+horizon-1. Training only; a forecast has no answers."""
        z = self.target_scaler.transform(frame[TARGET].to_numpy())
        _, Y = make_windows(z, origin_positions, input_len=self.input_len, horizon=horizon)
        return Y

    def to_dict(self) -> dict:
        # Plain lists, dicts and numbers, so it fits in a checkpoint that
        # loads with torch.load(weights_only=True).
        return {
            "columns": list(self.columns),
            "scalers": {c: s.to_dict() for c, s in self.scalers.items()},
            "calendar": self.calendar,
            "input_len": self.input_len,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "InputSpec":
        return cls(
            columns=tuple(d["columns"]),
            scalers={c: Standardizer.from_dict(s) for c, s in d["scalers"].items()},
            calendar=bool(d["calendar"]),
            input_len=int(d["input_len"]),
        )
