# Decisions

Short notes on each data and modelling decision, and the reason for it.

## Data

**All timestamps are in UTC.** On real Rome clocks, one night in March has 23 hours (02:00 is skipped) and one night in October has 25 (02:00 happens twice). Converting our UTC data to Rome time with pandas shows this: 2026-03-29 has 23 local hours and 2025-10-26 has 25. That breaks two things we rely on: "24 rows = one day" and "the same hour yesterday is 24 rows back". UTC never changes its clocks, so every day has exactly 24 rows. One side effect: Trento is UTC+1 in winter and UTC+2 in summer, so the hottest part of the day shows up an hour or two earlier on the clock than it would in local time.

Open-Meteo's local-time option goes wrong in a different way. When asked for `timezone=Europe/Rome`, it applies one fixed offset to the whole response, taken from the start date (`utc_offset_seconds` = 3600 for a request starting in March). There are no gaps or repeated hours, but after the clock change every label is an hour off: the value it labels 13:00 on 2026-03-30 is really from 12:00 UTC, which was 14:00 in Rome that day. Requesting UTC avoids both problems.

**Fixed date range: 2023-11-01 00:00 to 2026-10-31 23:00 UTC (26,304 hours).** With fixed dates, re-running the download gives the same file. The range ends a month before the download, because the archive's most recent days are provisional and get revised.

**Source: Open-Meteo archive, `models=era5_seamless`.** Open-Meteo's default blends different sources depending on the date, which could put an artificial jump in the series. `era5_seamless` is one consistent reanalysis (a weather model re-run over past observations to fill a regular grid). It uses ERA5-Land (about 9 km grid) for temperature and humidity, and ERA5 (about 25 km) for surface pressure, which ERA5-Land doesn't provide here. The finer grid matters because Trento sits in a narrow valley. Open-Meteo picked the grid cell at 46.10, 11.10 and adjusts values to an elevation of 193 m. These are modelled values, not readings from a weather station.

**Variables: `temperature_2m` (°C, the target), `relative_humidity_2m` (%), `surface_pressure` (hPa).** Humidity and pressure are downloaded now so later stages can use them as extra inputs without downloading again.

**Raw file saved exactly as received** (`data/raw/trento_hourly_utc.csv`, not committed to git). The download found no missing, duplicated or empty hours, so no cleaning was needed.

## Exploration

**The test year is the last 365 days: 2025-11-01 00:00 to 2026-10-31 23:00 UTC.** Exploration plots other than the full time plot use only the two years before it. Looking at the test year before modelling is a mild form of leakage: if what you see there shapes the model, the test score comes out too optimistic. The full time plot shows the test year shaded, so it's always clear which part is held out.

**STL components are for description only, never model inputs.** STL looks at hours on both sides of each point, including later ones, so using its trend or seasonal values at time t to forecast from t would leak the future.

## Forecasting setup

**Forecaster interface: `forecaster(history) -> array of 24 floats`** (defined in `src/trento_forecast/interface.py`). `history` is the full table (all three variables) with every row strictly before the forecast origin. Every model, from the baselines to a neural network, has the same shape. The evaluator never needs to know what's inside, and it controls what data the model sees. A model that needs training is trained beforehand, on data before the test year, and wrapped in a class with `__call__`.

**Forecast origins are at 00:00 UTC and each forecast covers one UTC day.** The last known hour is 23:00 the evening before. Horizon 1 is 00:00 and horizon 24 is 23:00. Because every forecast starts at the same time of day, a given horizon always means the same hour of the day. When we look at error by horizon, "how far ahead" and "what time of day" are mixed together.

**Baselines: persistence (repeat the 23:00 value 24 times) and seasonal naive (copy yesterday's 24 hours).** Neither needs training, and they set the bar any real model has to beat. Seasonal naive checks that its 24 input rows are 24 consecutive hours. If there were a gap, "24 rows back" would no longer be "the same hour yesterday".

**Two more baselines: shifted seasonal naive and climatology.**
- **Shifted seasonal naive** is yesterday's 24 hours plus a shift: the latest reading minus the reading 24 hours earlier. The shift counts fully at horizon 1 and fades in a straight line to zero at horizon 24. On the two pre-test years we compared three versions:

  | Version | MAE |
  |---|---|
  | Plain seasonal naive | 1.63 |
  | Full shift at every horizon | 1.73 |
  | Fading shift | 1.42 |

  The full shift fails because the change over the last 24 hours tends to partly reverse over the next 24 (correlation −0.18). The fade is a fixed choice, not tuned. Picking between versions on the pre-test years and only then running the test year is the same rule a trained model follows.
- **Climatology** is the average for each (day of year, UTC hour) over the two training years, smoothed over a 31-day window. The window is a fixed choice, not tuned. It's the standard weather-forecasting baseline: "skill over climatology" says how much a forecast gains from knowing the current weather rather than just the date. It's built from pre-test data only, and it refuses to forecast from an origin inside its own training period. Two years is short for a climatology (weather services use 30), so it partly reflects what 2024 and 2025 happened to be like.

## Evaluation

**Rolling-origin evaluation over the test year: 365 forecasts, one per day at 00:00 UTC** (`src/trento_forecast/evaluation.py`). For each origin, the forecaster gets a copy of every row strictly before it, and its 24 values are compared with what happened. This copies how the model would be used for real: each morning, forecast the day using only what's already known. Earlier test-year days are allowed as input once they're in the past, but never for training.

**Metrics: MAE and RMSE, overall and for each horizon 1 to 24.** MAE (mean absolute error) is the average size of a miss in °C. RMSE (root mean squared error) squares each miss before averaging, then takes the square root, so a few big misses push it up much more than many small ones. When RMSE sits well above MAE, the errors include some large misses. The overall figures pool all 365 × 24 errors; overall RMSE is not the average of the 24 per-horizon RMSEs.

**The evaluator refuses data that isn't one row per UTC hour with no gaps.** It finds "the next 24 hours" by counting rows, so a gap would shift everything silently. Origins whose next 24 hours contain a missing value are skipped and listed, not dropped quietly.

**Tested in `tests/test_evaluation.py`.** A "spy" forecaster checks that the newest hour it's given is always exactly one hour before the origin. Breaking the evaluator on purpose, by handing over the origin hour too, makes that test fail. The other tests check the scores against hand-worked answers on synthetic data where every day is identical.

## Baseline results (test year, 2025-11-01 to 2026-10-31)

**The bar to beat is shifted seasonal naive: MAE 1.34 °C, RMSE 1.87 °C.**

| Baseline | MAE | RMSE | Skill vs climatology |
|---|---|---|---|
| Shifted seasonal naive | 1.34 | 1.87 | 0.47 |
| Seasonal naive | 1.56 | 2.11 | 0.38 |
| Climatology | 2.52 | 3.11 | 0 |
| Persistence | 2.65 | 3.38 | −0.05 |

- Shifted seasonal naive beats plain seasonal naive on 68% of days. Its MAE at horizon 1 is 0.27 °C, better than persistence's 0.49. From 11:00 to 22:00 UTC it's slightly worse than plain seasonal naive, by up to 0.06 °C.
- Persistence runs 1.4 °C too cold because it repeats a nighttime value.
- Climatology runs 0.66 °C too cold because the test year was warmer than the training years.
- The remaining gap for a real model is in the afternoon and evening hours, and on days the weather changes.

**Error by horizon mostly reflects the time of day.** Persistence's error peaks at 13:00 UTC because that's when the afternoon is furthest from the night value it repeats. Seasonal naive's is flat because every value it forecasts is exactly 24 hours old. Any later model should be compared hour by hour, not just on the overall number.

**Season rankings from a single test year are not reliable.** Seasonal naive was best in summer in the two earlier years, but not in the test year. The seasons differ by only 0.1 to 0.4 °C, with about 90 days in each.

**Keeping 00:00 UTC origins doesn't flatter later models.** Running the test year with origins at each of the 24 hours of the day, persistence's MAE ranges from 2.47 °C (22:00 UTC origin) to 4.02 °C (06:00 UTC). At 00:00 UTC it's 2.65, close to its best. It does worst when it repeats a daily extreme: the dawn minimum or the afternoon peak. Seasonal naive scores 1.56 °C at every origin hour, because each value it forecasts is 24 hours old whatever the origin. 00:00 UTC is also one of the two main daily runs of the ECMWF forecast model. The honest bar for any model is the strongest baseline (now shifted seasonal naive), not persistence.
