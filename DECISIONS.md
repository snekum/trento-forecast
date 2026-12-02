# Decisions

Short notes on each data and modelling decision, and the reason for it.

## Data

**All timestamps are in UTC.** On real Rome clocks, one night in March has 23 hours (02:00 is skipped) and one night in October has 25 (02:00 happens twice). Converting our UTC data to Rome time with pandas shows this: 2026-03-29 has 23 local hours and 2025-10-26 has 25. That breaks two things we rely on: "24 rows = one day" and "the same hour yesterday is 24 rows back". UTC never changes its clocks, so every day has exactly 24 rows. One side effect: Trento is UTC+1 in winter and UTC+2 in summer, so the hottest part of the day shows up an hour or two earlier on the clock than it would in local time.

Open-Meteo's local-time option goes wrong in a different way. When asked for `timezone=Europe/Rome`, it applies one fixed offset to the whole response, taken from the start date (`utc_offset_seconds` = 3600 for a request starting in March). There are no gaps or repeated hours, but after the clock change every label is an hour off: the value it labels 13:00 on 2026-03-30 is really from 12:00 UTC, which was 14:00 in Rome that day. Requesting UTC avoids both problems.

**Fixed date range: 2016-11-01 00:00 to 2026-10-31 23:00 UTC (87,648 hours, ten years).** With fixed dates, re-running the download gives the same file. The range ends a month before the download, because the archive's most recent days are provisional and get revised.

**Extended from three years to ten in stage 2.** Stage 1 used 2023-11-01 onward (26,304 hours). For trained models we want train, validation and test to be at least a year each, and more than one year to train on, so we moved the start back to 2016-11-01. The end stayed put, so the test year is unchanged. We checked the three overlapping years value by value against the first download, and every value in all three columns is identical, so every stage 1 number stands. Persistence and both seasonal naive baselines only look at the last 25 hours, so more history can't change their scores, and rerunning notebook 02 confirmed it. Only climatology changed (see the baseline results). Notebook 01 is pinned to the original three years, since its written findings were measured on them.

**The test year is the warmest of the ten.** Mean temperature per November-to-October year was 13.2 to 14.2 °C from 2016 to 2020, 14.6 to 15.2 °C from 2021 to 2024, and 15.39 °C in the test year. The nine pre-test years average 14.25 °C. Anything that learns the typical level from the past (climatology, or a network's bias term) will tend to run cold on the test year. A model that reads the level from the last few days shouldn't care as much.

**Source: Open-Meteo archive, `models=era5_seamless`.** Open-Meteo's default blends different sources depending on the date, which could put an artificial jump in the series. `era5_seamless` is one consistent reanalysis (a weather model re-run over past observations to fill a regular grid). It uses ERA5-Land (about 9 km grid) for temperature and humidity, and ERA5 (about 25 km) for surface pressure, which ERA5-Land doesn't provide here. The finer grid matters because Trento sits in a narrow valley. Open-Meteo picked the grid cell at 46.10, 11.10 and adjusts values to an elevation of 193 m. These are modelled values, not readings from a weather station.

**Variables: `temperature_2m` (°C, the target), `relative_humidity_2m` (%), `surface_pressure` (hPa).** Humidity and pressure are downloaded now so later stages can use them as extra inputs without downloading again.

**Raw file saved exactly as received** (`data/raw/trento_hourly_utc.csv`, not committed to git). The download found no missing, duplicated or empty hours, so no cleaning was needed.

## Exploration

**The test year is the last 365 days: 2025-11-01 00:00 to 2026-10-31 23:00 UTC.** Exploration plots other than the full time plot use only the two years before it (2023-11 to 2025-10, the data we had in stage 1). Looking at the test year before modelling is a mild form of leakage: if what you see there shapes the model, the test score comes out too optimistic. The full time plot shows the test year shaded, so it's always clear which part is held out.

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

  The full shift fails because the change over the last 24 hours tends to partly reverse over the next 24 (correlation −0.18). The fade is a fixed choice, not tuned. Picking between versions on the pre-test years and only then running the test year is the same rule a trained model follows. These numbers were measured on 2023-11 to 2025-10, the only pre-test data we had in stage 1. They still stand; we didn't re-choose the design on the longer history.
- **Climatology** is the average for each (day of year, UTC hour) over all the years before the test year, smoothed over a 31-day window. The window is a fixed choice, not tuned. It's the standard weather-forecasting baseline: "skill over climatology" says how much a forecast gains from knowing the current weather rather than just the date. It's built from pre-test data only, and it refuses to forecast from an origin inside its own training period. In stage 1 it was built from two years. Since stage 2 it uses nine (weather services use 30).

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
| Climatology (9 years) | 2.52 | 3.07 | 0 |
| Persistence | 2.65 | 3.38 | −0.05 |

- Shifted seasonal naive beats plain seasonal naive on 68% of days. Its MAE at horizon 1 is 0.27 °C, better than persistence's 0.49. From 11:00 to 22:00 UTC it's slightly worse than plain seasonal naive, by up to 0.06 °C.
- Persistence runs 1.4 °C too cold because it repeats a nighttime value.
- Climatology runs 1.13 °C too cold because the test year was warmer than any of the nine years it's built from.
- **Rebuilding climatology from nine years instead of two left its MAE at 2.52, for two reasons that cancel.** The shape improved: with the overall bias taken out, its error falls from 2.41 to 2.26 °C, because each average draws on more weather. The level got worse: the bias grows from −0.66 to −1.13 °C, because the older years were cooler. RMSE fell slightly (3.11 to 3.07). Skill scores for the other models are unchanged, since they divide by climatology's MAE.
- The remaining gap for a real model is in the afternoon and evening hours, and on days the weather changes.

**Error by horizon mostly reflects the time of day.** Persistence's error peaks at 13:00 UTC because that's when the afternoon is furthest from the night value it repeats. Seasonal naive's is flat because every value it forecasts is exactly 24 hours old. Any later model should be compared hour by hour, not just on the overall number.

**Season rankings from a single test year are not reliable.** Seasonal naive was best in summer in the two earlier years, but not in the test year. The seasons differ by only 0.1 to 0.4 °C, with about 90 days in each.

**Keeping 00:00 UTC origins doesn't flatter later models.** Running the test year with origins at each of the 24 hours of the day, persistence's MAE ranges from 2.47 °C (22:00 UTC origin) to 4.02 °C (06:00 UTC). At 00:00 UTC it's 2.65, close to its best. It does worst when it repeats a daily extreme: the dawn minimum or the afternoon peak. Seasonal naive scores 1.56 °C at every origin hour, because each value it forecasts is 24 hours old whatever the origin. 00:00 UTC is also one of the two main daily runs of the ECMWF forecast model. The honest bar for any model is the strongest baseline (now shifted seasonal naive), not persistence.

## Neural models (stage 2)

**PyTorch, CPU build only.** The first models are small (the linear model has 4,056 weights) and train on about 70,000 examples, so a GPU wouldn't save meaningful time. The CPU build is also what CI will install later, and it needs no special package index. Trained checkpoints go in `models/` and stay out of git, because the notebook rebuilds them from a fixed seed.

**Training examples come from a sliding window: one week in, one day out.** For an origin at hour p, the input is the 168 hours before it and the answer is the 24 hours from p onward. This is the same "everything strictly before the origin" rule the evaluator uses, so a model sees the same kind of input in training as in the test (`src/trento_forecast/windows.py`).

**Split by time, in whole years: train 2016-11-01 to 2024-10-31, validation 2024-11-01 to 2025-10-31, test 2025-11-01 to 2026-10-31.**
- **Why not a random split.** Neighbouring windows share 191 of their 192 hours. A random split would put a near-copy of almost every validation example into training, so validation would measure recall, not forecasting. It would also let the model train on later weather than it's validated on, which never happens in real use.
- **The rule.** A window belongs to a period only if its whole answer lies in that period: training answers end before 2024-11-01, validation answers before 2025-11-01. Inputs may reach back into the earlier period, because those hours would already be known. A test fails if training answers are allowed to cross into validation, and we checked it does fail by breaking the rule on purpose.
- **Whole years**, so validation covers every season once and the stopping decision isn't tuned to one time of year.

**Training uses an origin at every hour; validation uses midnights only.** Midnight-only training would give about 2,900 examples from eight years. Every hour gives 69,937, and the model sees every time of day, so it has to work out the time of day from the shape of the last week. That's easy given how strong the daily cycle is. Validation uses the 365 midnight origins because the test year is scored at midnight, so the stopping decision is based on the same task.

**Temperatures are standardised with one mean and one standard deviation, fitted on the training rows only** (`src/trento_forecast/scaling.py`). Every value becomes (x − 14.21) / 7.84, where 14.21 °C and 7.84 °C are the mean and standard deviation of 2016-11-01 to 2024-10-31. Networks learn more easily from numbers around 0 with a spread of about 1.
- **One pair for the whole series**, not one per input hour, so a given temperature maps to the same number in the input and in the answer.
- **Training rows only**, because anything fitted on validation or test data passes information from those periods into the model. Fitting on all ten years would give a mean of 14.37 instead of 14.21, nudging the model's sense of "normal" towards the warmer test year. The effect is small here, but the rule is what keeps it zero. The test year comes out at +0.15 in scaled units, so the model has to read the warmth from its input, as it would in real use.
- **Saved with the model.** The two numbers go into the same checkpoint file as the weights, as plain floats, so the forecaster scales new data exactly as training did, and the file still loads with `torch.load(weights_only=True)`.

**The first trained model is linear: one `nn.Linear(168, 24)` layer, 4,056 weights** (`LinearNet` in `src/trento_forecast/networks.py`). Each forecast hour is its own weighted sum of the last 168 hours plus a constant. We start here for two reasons:
- **It tests the pipeline.** Linear regression trained on squared error has an exact best answer that `np.linalg.lstsq` computes directly. If gradient descent doesn't get close to it, the bug is in our training code, not the model.
- **It contains the baselines.** Persistence, seasonal naive and shifted seasonal naive are all particular choices of the weight table, and a test sets those weights by hand to check it reproduces them exactly. So on the training years, the fitted model can only match or beat them in squared error. Whether that carries over to the test year, and to MAE, is what the evaluation will tell us.

**Training: Adam, learning rate 1e-3, batch size 256, mean squared error on scaled values, up to 200 epochs, early stopping with patience 10** (`src/trento_forecast/training.py`).
- **Batch size 256.** We timed one epoch of the linear model at three batch sizes. Batch size 1 took 82 s per epoch (69,937 updates, each mostly fixed overhead). All rows at once took 0.1 s but made a single update, leaving the model nearly untrained (validation MAE 6.38 °C). Batch 256 took about 0.9 s per epoch for 274 updates, and reached in 1.5 s what batch size 1 reached in 82 s.
- **Early stopping on validation MAE in °C.** After each epoch we score the 365 validation midnights. We keep a copy of the weights from the best epoch so far, stop once 10 epochs pass without beating it, and return the best copy, not the last weights. Training loss keeps falling as long as training runs; validation shows when extra fitting stops helping on unseen days. We train on squared error (smooth, and the standard choice) but stop on MAE, the headline number we report.
- **One seed fixes everything.** The seed sets both the starting weights and the shuffle order, so a rerun gives the same model on the same machine. A test checks this. A different seed gives a different model, which is why we'll check a few seeds before trusting a small difference between models.
- **Checkpoints hold everything needed to forecast** (`src/trento_forecast/checkpoint.py`): the model name and sizes, the weights, the scaler's two numbers, the last hour of data used in training or validation, and the training settings. It's all plain data, so it loads with `torch.load(weights_only=True)`, which refuses to run code hidden in a file.

**Check: gradient descent lands next to the exact least-squares answer.** A linear model trained on squared error has an exact best solution, which `np.linalg.lstsq` computes directly. On the real training windows, our loop (63 epochs, best at epoch 53, 65 s) reached a training MSE of 0.0523 in scaled units, against 0.0516 for the exact solution, 1.4% higher. Validation MAE was 1.249 °C against 1.242, and the two models' validation forecasts differ by 0.13 °C on average. That rules out bugs in the loop, such as a missing `zero_grad()` or misaligned answers. The weight tables differ more than the forecasts (correlation 0.90): neighbouring hours are nearly identical inputs (condition number 507), so many tables give almost the same forecasts, and gradient descent moves slowly in those directions. So we judge models by their forecasts, not by reading individual weights.

**On the validation year the linear model scores MAE 1.25 °C, against 1.36 for shifted seasonal naive and 1.55 for seasonal naive.** This isn't a test result. Early stopping chose the epoch by looking at this year, so it leans slightly optimistic. The test year decides.

**Trained networks are wrapped as `NeuralForecaster`, which follows the same `forecaster(history) -> 24 values` contract as the baselines** (`src/trento_forecast/neural_forecaster.py`). The evaluator scores it exactly as it scored them. `NeuralForecaster.load(path)` rebuilds it from a checkpoint, so forecasting never needs the training data.
- **It does at forecast time exactly what training did:** take the last 168 hours, scale them with the saved training mean and std, run the network, and undo the scaling. A test cuts the same origin both ways, through `make_windows` as in training and through the forecaster, and requires identical output. If those two paths drifted apart (training-serving skew), the model would quietly be fed hours in the wrong columns. Planting an off-by-one on purpose makes that test fail.
- **It refuses origins at or before `data_until`** (2025-10-31 23:00 for our split), like Climatology refuses origins inside its training years. The first test origin, 2025-11-01 00:00, is the first hour it's allowed to forecast.
- **It checks the last 168 hours are consecutive UTC hours with no missing values**, using the evaluator's own check. The network learned "column 167 is the hour before the origin"; a gap would shift every column by an hour without raising an error.
