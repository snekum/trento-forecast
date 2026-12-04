"""Forecast 24 hours from saved models and the weather CSV.

    python -m trento_forecast.forecast
    python -m trento_forecast.forecast --origin 2026-10-30
    python -m trento_forecast.forecast --model models/linear_c.pt

With several models it prints their hour-by-hour average. The default is the
final pick: two MLP 64×2 runs, models/mlp64_seed0.pt and mlp64_seed1.pt,
averaged (notebooks 12 and 14).

This is what the Docker image runs. It reads a file rather than fetching live
data on purpose: the models learned from ERA5, and the latest days only come
from other sources (Open-Meteo's forecast models), whose values differ
slightly. With the same file, the container must print exactly what the
notebooks compute, which is how we check the image.

The forecast goes to standard output as CSV (time, temperature_2m), so it can
be piped or saved; a one-line note about the model goes to standard error,
so it doesn't end up in the CSV.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

from trento_forecast.interface import HORIZON, TARGET, Forecaster
from trento_forecast.neural_forecaster import AveragedForecaster, NeuralForecaster

DEFAULT_DATA = Path("data/raw/trento_hourly_utc_1979.csv")
# The final pick (notebook 14). A default here rather than in the Dockerfile:
# Docker replaces all default arguments as soon as any are given, so
# "docker run ... --origin 2026-10-30" would otherwise lose the model.
DEFAULT_MODELS = [Path("models/mlp64_seed0.pt"), Path("models/mlp64_seed1.pt")]


def load_weather(path: str | Path) -> pd.DataFrame:
    """The CSV from scripts/download_data.py, indexed by its UTC timestamps."""
    return pd.read_csv(path, parse_dates=["time"], index_col="time")


def forecast(model: Forecaster, weather: pd.DataFrame, origin: pd.Timestamp | None = None) -> pd.Series:
    """24 hourly temperatures in °C from `origin` (a midnight, UTC).

    Without an origin, it forecasts the day after the data ends: the only
    forecast whose answer isn't in the file, as in real use.
    """
    last = weather.index[-1]
    if origin is None:
        origin = last + pd.Timedelta(hours=1)
    origin = pd.Timestamp(origin)
    origin = origin.tz_localize("UTC") if origin.tzinfo is None else origin.tz_convert("UTC")

    # Every forecast we've scored started at 00:00 UTC and covers one UTC day,
    # so that's the only start this command offers.
    if (origin.hour, origin.minute, origin.second) != (0, 0, 0):
        raise ValueError(f"forecasts start at 00:00 UTC, got {origin}")
    history = weather[weather.index < origin]
    # The forecaster takes the hour after the last row as the origin. If the
    # file stopped earlier, it would quietly forecast from the wrong hour.
    if len(history) == 0 or history.index[-1] != origin - pd.Timedelta(hours=1):
        raise ValueError(f"the data ends at {last}, so the latest possible start is "
                         f"{last + pd.Timedelta(hours=1)}; got {origin}")

    values = model(history)
    times = pd.date_range(origin, periods=HORIZON, freq="h", name="time")
    return pd.Series(values, index=times, name=TARGET)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Forecast Trento's temperature for one UTC day.")
    parser.add_argument("--model", default=DEFAULT_MODELS, type=Path, nargs="+",
                        help="one or more checkpoints saved by the notebooks; with several, their forecasts are "
                             f"averaged (default: the final pick, {' '.join(str(p) for p in DEFAULT_MODELS)})")
    parser.add_argument("--data", default=DEFAULT_DATA, type=Path, help=f"hourly weather CSV (default: {DEFAULT_DATA})")
    parser.add_argument("--origin", help="first forecast hour, a date such as 2026-10-30 (00:00 UTC); "
                                         "default: the day after the data ends")
    args = parser.parse_args(argv)

    model = NeuralForecaster.load(args.model[0]) if len(args.model) == 1 else AveragedForecaster.load(args.model)
    try:
        result = forecast(model, load_weather(args.data), args.origin)
    except ValueError as e:
        # A plain message and exit code 2, not a traceback: these are mistakes
        # in the arguments, not bugs.
        print(f"error: {e}", file=sys.stderr)
        return 2
    members = model.members if isinstance(model, AveragedForecaster) else [model]
    names = ", ".join(f"{p.name} ({type(m.model).__name__})" for p, m in zip(args.model, members))
    note = "average of " if len(members) > 1 else ""
    print(f"{note}{names}; trained on data up to {model.data_until}", file=sys.stderr)
    result.round(2).to_csv(sys.stdout, lineterminator="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
