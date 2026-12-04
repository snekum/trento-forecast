# Trento temperature forecast

[![tests](https://github.com/snekum/trento-forecast/actions/workflows/tests.yml/badge.svg)](https://github.com/snekum/trento-forecast/actions/workflows/tests.yml)

Forecasting the next 24 hours of temperature in Trento, Italy, one hour at a time, from the weather of the past week. I built this to learn time series forecasting properly: how to split time-ordered data, how to score a forecast honestly, when a neural network actually beats simple rules, and how to package a model so it runs somewhere other than my laptop.

Every modelling and data decision, with its reasoning and the numbers behind it, is in [DECISIONS.md](DECISIONS.md). The notebooks in [notebooks/](notebooks/) are numbered in the order the work happened.

## The problem

- **Data:** hourly 2 m temperature, relative humidity and surface pressure for Trento from the [Open-Meteo](https://open-meteo.com/) historical archive, November 1979 to October 2026 (412,008 hours). The source is ERA5 reanalysis (`era5_seamless`): a weather model re-run over past observations to fill a regular grid, so these are modelled values for a 9 km grid cell, not readings from a weather station.
- **Task:** every day at 00:00 UTC, forecast the 24 hourly temperatures of that day, using only the hours before it.
- **Score:** mean absolute error (MAE) in °C, averaged over every forecast hour. RMSE and bias are reported alongside.
- **Test year:** 2025-11-01 to 2026-10-31, 365 forecasts. Nothing was trained or chosen on it. Choices were made on three earlier validation years (2022-23, 2023-24, 2024-25), each model trained only on the years before the one it's checked on.

## Results on the test year

![Test-year MAE for each model](docs/test_year_mae.png)

| Model | MAE (°C) | RMSE (°C) | Bias (°C) |
|---|---|---|---|
| **Two MLP runs averaged (final pick)** | **1.085** | 1.483 | −0.03 |
| MLP, 64×2 hidden units (mean of 3 runs) | 1.116 | 1.518 | −0.02 |
| NHITS (mean of 3 runs) | 1.124 | 1.574 | −0.03 |
| Linear, least squares | 1.177 | 1.642 | −0.05 |
| Shifted seasonal naive (best baseline) | 1.338 | 1.866 | 0.00 |
| Seasonal naive (copy yesterday) | 1.561 | 2.111 | 0.00 |
| Persistence (repeat the last hour) | 2.654 | 3.384 | −1.40 |
| Climatology (30-year average for that date and hour) | 3.010 | 3.566 | −2.12 |

- The final pick is off by 1.09 °C on an average hour, 19% less than the best simple rule. It was chosen on the validation years before the test year was scored, and the ranking came out the same on both.
- The MLP and NHITS are tied: the gap is too small to be real on three validation years (notebook 12). Averaging two training runs of the MLP gains about 0.03 °C, because part of each run's error is random and the average cancels some of it.
- No trained model runs cold in the warmest year of the decade. Climatology does, by 2.1 °C, because Trento warmed about 0.65 °C per decade since 1980.

![Error by hour ahead](docs/test_year_by_hour.png)

NHITS is best for the first eight hours or so; the averaged MLP is best after that. Every model's error peaks in the afternoon, when how much the day warms up varies most.

## What I did

1. **Data and exploration** (notebooks 01, 02). Downloaded in UTC so every day has exactly 24 hours (local time skips or repeats an hour at the clock change). Checked for gaps, duplicates and empty values (none). Found the test year is the warmest of the decade, which matters for any model that learns a "typical" level from the past.
2. **Baselines and an honest evaluator.** Persistence (repeat the last hour), seasonal naive (copy yesterday), shifted seasonal naive (yesterday, shifted by how much warmer or cooler it is now) and climatology (the long-run average for that date and hour). The evaluator hands each model only the rows before each forecast start, and a test fails if it ever passes one more.
3. **Splits without leakage** (03). Training windows overlap their neighbours by 191 of 192 hours, so a random train/validation split would put a near-copy of almost every validation example into training. I split by time in whole years instead, and counted what a random split would have leaked.
4. **A linear model and an MLP in plain PyTorch** (03, 04, 05). One week of hourly values in, 24 values out. Scalers fitted on training rows only and saved inside the checkpoint. Tried adding humidity, pressure and calendar inputs; the calendar helped on validation but not on the warmer test year, because it learned a seasonal level from cooler years.
5. **More history** (06, 07). A learning curve showed the MLP was short of data, not of size: with 8 years it lost to the linear model, and with 45 years (from 1979) it beat it in every validation year. Validation moved to three rolling years at the same time.
6. **NHITS as a reference model** (08, 11), via `neuralforecast`, kept as an optional extra. It ties the MLP over 24 hours. It's better in the first ~10 hours and the MLP is better after that.
7. **Bigger MLPs, dropout, longer horizons** (09, 10, 13). Bigger MLPs memorised the training years; dropout slowed that but didn't close the gap to the small one. Skill over climatology falls from 0.54 on day 1 to 0.04 on day 7: one location's past says little about the weather a week out.
8. **Is a gap real?** (12). A paired block bootstrap over forecast days, with the Diebold–Mariano test as a cross-check, showed the MLP–NHITS tie is real, and that averaging two training runs of the MLP is a real gain (0.03 °C). The rules for "real" and "worth it" were fixed before the runs.
9. **The test year, opened once** (14), for the final pick and the best version of each other model.
10. **Packaging.** A forecast command (`python -m trento_forecast.forecast`) and a Docker image that runs it. On Linux the image installs CPU-only PyTorch, which cut 2.45 GB of unused GPU libraries; the container's output matches the laptop's exactly.

## Limits

- **One location.** The model only sees Trento's own past. Weather arrives from somewhere: the obvious next step is to give it the surrounding grid (upwind valleys, the Po plain, the Alps) from the same ERA5 data, which turns this into a spatio-temporal problem.
- **Reanalysis, not observations.** The target is ERA5's estimate for a grid cell, not a thermometer in Trento. ERA5 also blends in observations from a 12-hour window, so the last three input hours (21:00 to 23:00 UTC) have seen observations up to 09:00 on the forecast day. Every model, baselines included, gets this, so all scores are somewhat better than live use would give.
- **Inputs arrive late.** ERA5 is published about 5 days behind real time, so the forecast command reads a file. Running it live would mean taking inputs from a forecast model instead, then logging forecasts and scoring them against ERA5 once it arrives.
- **One test year.** 365 forecasts from the warmest year of the decade. Differences under about 0.02 °C between models aren't meaningful (notebook 12 measures this).

## Next steps

- Neighbouring grid cells as inputs (the spatio-temporal version).
- Live inputs, a forecast log, and a rolling score against the baselines once ERA5 catches up.

## Running it

Needs [uv](https://docs.astral.sh/uv/). Python 3.12.

```bash
uv sync                      # add --extra nhits for notebooks 08, 11, 12, 14
uv run python scripts/download_data.py --start 1979-11-01 --out data/raw/trento_hourly_utc_1979.csv
uv run pytest                # 101 tests; GitHub Actions runs them on every push
```

The notebooks train their own models and cache every run under `data/runs/` (not in git). A full rerun of all notebooks takes several hours on a laptop CPU.

Forecast the day after the data ends with the final pick (notebook 14 saves the two MLP runs; given several checkpoints, the command averages them hour by hour):

```bash
uv run python -m trento_forecast.forecast                       # the final pick, the day after the data ends
uv run python -m trento_forecast.forecast --origin 2026-10-30
uv run python -m trento_forecast.forecast --model models/linear_c.pt
```

Or with Docker (data and models are mounted, not copied into the image):

```bash
docker build -t trento-forecast .
docker run --rm -v ./data:/app/data -v ./models:/app/models trento-forecast   # serves the final pick
```

## Layout

```
src/trento_forecast/   data windows, scalers, models, training, evaluation, forecast command
tests/                 pytest suite (leakage checks, hand-worked scores, checkpoint round trips)
notebooks/             01 to 14, in the order the work happened
scripts/               data download
DECISIONS.md           every decision and why
Dockerfile             the forecast command in a CPU-only Linux image
```
