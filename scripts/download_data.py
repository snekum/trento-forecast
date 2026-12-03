"""Download hourly weather for Trento from the Open-Meteo archive API.

Saves a CSV (data/raw/trento_hourly_utc.csv by default) and prints checks for
missing hours, duplicated hours and empty values. The file is saved exactly as received:
any cleaning happens later, in code we can see, so the raw file is always
a faithful copy of the source.

Run from the project root:  uv run python scripts/download_data.py
The long history used from notebook 06 on:
    uv run python scripts/download_data.py --start 1979-11-01 --out data/raw/trento_hourly_utc_1979.csv
"""

import argparse
from pathlib import Path

import pandas as pd
import requests

API_URL = "https://archive-api.open-meteo.com/v1/archive"

LATITUDE = 46.07
LONGITUDE = 11.12

# Fixed dates rather than "the last N years from today", so re-running the
# script gives the same file. Ending a month before the download date keeps us
# clear of the most recent days, which the archive fills with provisional
# values and revises later.
#
# Ten years, so train, validation and test can each be at least a full year
# (train 8, validation 1, test 1). The start was moved back from 2023-11-01 in
# stage 2; the end stays put so the test year doesn't change.
#
# --start overrides the start for the long history (from 1979, the first year
# with satellite observations in ERA5; see DECISIONS.md). It goes to a separate
# file: the split trains on everything before the validation year, so swapping
# the default file would quietly change the results of notebooks 03 to 05.
START_DATE = "2016-11-01"
END_DATE = "2026-10-31"

# Temperature is the target. Humidity and pressure are downloaded now so later
# stages can use them as extra inputs without another download.
VARIABLES = ["temperature_2m", "relative_humidity_2m", "surface_pressure"]

# Open-Meteo's default ("best_match") switches between sources depending on the
# date, which could put a jump in the series that has nothing to do with the
# weather. era5_seamless is one consistent reanalysis: ERA5-Land (about 9 km
# grid, better for a narrow Alpine valley) for temperature and humidity, and
# ERA5 (about 25 km) for surface pressure, which ERA5-Land doesn't provide here.
MODEL = "era5_seamless"

OUT_PATH = Path("data/raw/trento_hourly_utc.csv")


def download(start_date: str) -> pd.DataFrame:
    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "start_date": start_date,
        "end_date": END_DATE,
        "hourly": ",".join(VARIABLES),
        # UTC has no daylight-saving changes, so every day has exactly 24 hours
        # and no hour appears twice. See DECISIONS.md.
        "timezone": "GMT",
        "models": MODEL,
    }
    # 47 years comes back as one large JSON reply, so allow more time than
    # the 10-year download needed.
    response = requests.get(API_URL, params=params, timeout=600)
    response.raise_for_status()
    payload = response.json()

    print(f"Grid cell used: lat {payload['latitude']}, lon {payload['longitude']}, "
          f"elevation {payload['elevation']} m")
    print(f"Units: {payload['hourly_units']}")

    df = pd.DataFrame(payload["hourly"])
    # The API returns naive strings like "2023-11-01T00:00"; we asked for GMT,
    # so we mark them as UTC explicitly. That way pandas will refuse to mix them
    # with local-time timestamps by accident later on.
    df["time"] = pd.to_datetime(df["time"]).dt.tz_localize("UTC")
    return df


def check(df: pd.DataFrame, start_date: str) -> None:
    expected = pd.date_range(
        start=pd.Timestamp(start_date, tz="UTC"),
        end=pd.Timestamp(END_DATE, tz="UTC") + pd.Timedelta(hours=23),
        freq="h",
    )
    actual = pd.DatetimeIndex(df["time"])

    duplicated = actual[actual.duplicated()]
    missing = expected.difference(actual)
    unexpected = actual.difference(expected)

    print(f"\nRows: {len(df)} (expected {len(expected)})")
    print(f"Range: {actual.min()} to {actual.max()}")
    print(f"Duplicated timestamps: {len(duplicated)}")
    if len(duplicated):
        print(duplicated[:10].tolist())
    print(f"Missing timestamps: {len(missing)}")
    if len(missing):
        print(missing[:10].tolist())
    print(f"Timestamps outside the requested range: {len(unexpected)}")
    print(f"Timestamps in time order: {actual.is_monotonic_increasing}")
    print("Empty values per column:")
    print(df[VARIABLES].isna().sum().to_string())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default=START_DATE)
    parser.add_argument("--out", type=Path, default=OUT_PATH)
    args = parser.parse_args()

    df = download(args.start)
    check(df, args.start)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
