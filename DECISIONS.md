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

## Results (test year, 2025-11-01 to 2026-10-31)

**The best baseline is shifted seasonal naive: MAE 1.34 °C, RMSE 1.87 °C. The current bar is MLP 64 × 2: MAE 1.21 °C, RMSE 1.67 °C averaged over three seeds (the saved model, seed 0 chosen on validation: 1.20 / 1.68).**

| Model | MAE | RMSE | Skill vs climatology |
|---|---|---|---|
| MLP 64×2 (stage 2; mean of 3 seeds, range in brackets) | 1.21 (1.20–1.23) | 1.67 (1.66–1.68) | 0.52 |
| Linear model (stage 2; mean of 2 seeds) | 1.24 (1.23–1.25) | 1.72 (1.72–1.72) | 0.51 |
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

**PyTorch, CPU build only.** The first models are small (the linear model has 4,056 weights) and train on about 70,000 examples, so a GPU wouldn't save meaningful time. The CPU build is also what CI will install later. (On Windows it needs no special package index. On Linux it does; see "Running it elsewhere".) Trained checkpoints go in `models/` and stay out of git, because the notebook rebuilds them from a fixed seed.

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

**Linear model on the test year: MAE 1.23 °C, RMSE 1.72 °C, against 1.34 and 1.87 for shifted seasonal naive. Both are 8% lower, and it's the new bar** (`notebooks/03_linear_and_splits.ipynb`, checkpoint `models/linear.pt`, seed 0, best epoch 53 of 63).
- **Lower MAE at all 24 horizons.** The gain is 0.12 to 0.18 °C from 01:00 to 12:00 UTC and 0.02 to 0.04 °C at 21:00 to 23:00. The afternoon (12:00 to 16:00 UTC, MAE 1.56 to 1.65) is still the weakest part.
- **Beats shifted seasonal naive on 63% of days, and in every season.** It doesn't fix the big weather changes: 4.1 °C off on the 26 March 2026 cold snap, where persistence managed 2.1.
- **No bias (−0.006 °C) on the warmest test year of the ten.** Each row of weights adds up to 0.97 to 1.03, and the leftover constant is −0.40 to +0.50 °C. So the forecast is a blend of past temperatures and moves with the current level, where climatology learned the cooler past's level and runs 1.13 °C cold.
- **What it learned:** heavy weight on the latest hour for the first horizons (1.16 at horizon 1, 0.44 at horizon 13), plus the same hour on each of the previous seven days (0.23 for yesterday at horizon 13, about 0.05 to 0.08 for each earlier day). It's persistence and a week-averaged seasonal naive, mixed by the data.
- **Validation (1.249) and test (1.230) agree**, so stopping on the validation year didn't visibly flatter it. This is one seed and one test year; an 8% gap that holds at every hour is very unlikely to be noise, but small gaps between later models will need several seeds.

**Counted, not trained: what a random split would have leaked** (last section of notebook 03). We shuffled every hourly origin before the test year and held out one ninth, the same share as one year in nine. That leaves 69,953 training windows, almost exactly our 69,937. Then we measured how close each validation window sits to the training set:

| | Random split | Time split (ours) |
|---|---|---|
| Validation windows with a training window within 1 hour | 98.7% | 0% |
| ... within 24 hours | 100% | 0.3% (the first validation day only) |
| Median distance to the nearest training window | 1 hour | 4,392 hours (about six months) |
| Validation answer hours that were also training answers | 100% | 0% |

Under a random split, the validation score would be measured on hours the model was trained to predict, so it would mostly measure memory, and early stopping would trust it. Under the time split no validation answer was ever a training answer, which is why validation (1.249) predicted the test score (1.230) so well. We didn't train a model on the random split. The counts show the leak directly, and a model with 4,056 weights can't memorise much, so the score gap could have looked misleadingly small.

**The MLP: linear layers with a ReLU bend between them** (`MLP` in `src/trento_forecast/networks.py`). The default is 168 → 256 → 256 → 24, which is 115,224 weights, 28 times the linear model. Width and depth are hyperparameters, chosen on the validation year (next steps). The output layer has no ReLU, because temperatures can be negative.
- **Why the bend.** Without an activation function between them, stacked linear layers multiply out into one weight table, the linear model again. A test proves it on a pattern no weighted sum can follow: the answer is the size of the last input, whatever its sign (a V shape). The linear model gets validation MAE 0.484, barely better than predicting the average (0.490). A small MLP with one hidden layer of 32 units gets 0.017. With ReLU swapped for "do nothing", the same MLP scores 0.483, the same as linear.
- **Why ReLU** (`max(0, x)`) and not sigmoid or tanh: those flatten out for large inputs and then pass almost no gradient back, so learning stalls. ReLU doesn't flatten for positive values and is the standard default. Its known weakness is units stuck at 0 ("dead"), which we'll measure after training rather than assume. We don't sweep activation functions: for a small MLP they rarely matter compared with size and inputs.

**First MLP run (256 × 2, seed 0), validation year only** (`notebooks/04_mlp.ipynb`). The test year stays closed until the size is chosen and several seeds are trained.
- **Validation MAE 1.212 °C against 1.249 for the linear model (RMSE 1.600 against 1.667), but it wins on only 54% of days.** Its validation MAE swings between 1.21 and 1.30 from epoch to epoch, and the best epoch is the lowest of those swings, so part of the lead is luck. Seeds will tell.
- **It fits the training years better than any linear model can:** training loss 0.042 against the least-squares floor of 0.0516. Its validation loss doesn't follow, and early stopping cut training at epoch 21 (best at 11). Training loss dropping below validation loss around epoch 17 was the first sign of memorising.
- **Worse for the first four hours (horizon 1: 0.32 °C against 0.18), better from 04:00 on by 0.03 to 0.09 °C, most of all from 11:00 to 15:00 UTC,** the afternoon where the linear model is weakest. The linear model copies the last reading almost exactly; the MLP has to rebuild that straight line from bent pieces. That suggests a *skip connection*: forecast = linear part + MLP part, so the straight path does the copying and the MLP learns only corrections.
- **Dead ReLU units:** none in hidden layer 1, 22 of 256 (9%) in hidden layer 2. Not enough to change the activation.

**Size sweep on the validation year (seed 0): smaller is better, and MLP 64 × 2 is the pick** (`notebooks/04_mlp.ipynb`).

| | Weights | Best epoch | Val MAE | Val RMSE |
|---|---|---|---|---|
| Linear | 4,056 | 53 | 1.249 | 1.667 |
| MLP 64×2 | 16,536 | 45 | 1.191 | 1.585 |
| MLP 256×1 | 49,432 | 22 | 1.198 | 1.591 |
| MLP 256×2 | 115,224 | 11 | 1.212 | 1.600 |
| MLP 256×3 | 181,016 | 9 | 1.222 | 1.621 |
| MLP 1024×2 | 1,247,256 | 6 | 1.245 | 1.624 |
| Linear + MLP 256×2 (skip connection) | 119,280 | 11 | 1.233 | 1.624 |

- **Validation MAE worsens at every step up in size, and the best epoch comes earlier (45 down to 6).** Bigger networks start memorising sooner. Last week's temperatures hold only a little non-linear pattern, and a small network captures it.
- **64×2 and 256×1 are within noise** (0.007 apart; epoch-to-epoch wobble 0.014 and 0.024). We set the rule that a tie goes to the smaller model before the sweep ran, so the pick is **64×2**: 16,536 weights, 4 times the linear model. All MLPs have lower RMSE than the linear model (fewer big misses), but they remain worse at 00:00 (0.24 for 64×2, against 0.18).
- **The skip connection didn't help, for a reason we checked.** Early stopping ends the joint model at epoch 11, when its MLP part peaks, but the straight linear path learns slowly (neighbouring hours are near-duplicates). The linear model alone, stopped at 11 epochs, puts only +0.48 on the last hour for horizon 1 (+1.16 when fully trained), and its 00:00 error is 0.36, matching the skip model's 0.38. The idea isn't disproved: the two parts learn at different speeds.
- **A warm-started skip connection didn't work either: validation MAE 1.255.** Its straight path started as the trained linear model and its MLP branch started at zero output, so at epoch 0 it *was* the linear model (1.249). It kept the copying (00:00 error 0.22; weight on the last hour stayed about 1.17), but never learned the afternoon (1.64 from 11:00 to 15:00, against 1.55 for MLP 64×2). It got worse in the first epoch and stopped at epoch 14 (best 4). The likely reason, not verified, is the same speed mismatch the other way round: early updates disturb the already-tuned straight path while the MLP branch needs dozens of epochs to learn corrections. The rule set beforehand required beating MLP 64×2 by more than about 0.02; it lost by 0.064, so **MLP 64×2 goes forward alone.**
- **Lesson:** we already knew the linear path needs about 50 epochs (step 5b) and the MLP stops around epoch 11 (M2). Those two facts predicted the first skip result. In standard residual networks the shortcut is the identity, with nothing to learn; ours was a learned layer, and learning it was the slow part.
- **Linear + MLP 64×2, trained jointly from scratch: validation MAE 1.219.** The earlier skip runs used 256×2 because they were planned before the sweep. With 64×2 the model trained longer (best epoch 25), as predicted, but the straight path still only reached +0.46 on the last hour, and the 00:00 error (0.25) matched plain 64×2's. The likely reason: joint training gives the job to whichever branch reduces the shared error fastest. The slow linear path loses that race to the MLP branch, and then gets little error signal left to learn from. It lost to MLP 64×2 by 0.028, so the skip-connection experiments end there: three versions (from scratch with 256×2, warm-started 256×2, from scratch with 64×2), none better than the plain small MLP.
- **Why the warm start went wrong, in fine-tuning terms:** a warm start followed by more training is fine-tuning, and we ran it with from-scratch settings. The learning rate stayed at 0.001, where fine-tuning usually uses something like 10 times smaller, and nothing was frozen. Our loop also only scores after each epoch, so the starting point (1.249) was never a candidate to return. The usual fixes (a smaller learning rate for the pretrained part, freezing it at first, scoring the starting model) are what a continual-learning setup would need too.
- **The warm start wasn't repeated with a 64×2 branch.** It used 256×2 because it was a follow-up to the first skip run and changed only one thing, how the straight path started, so any change in score could be traced to that. We decided not to run warm start plus 64×2 for three reasons:
  - The failure didn't depend on the branch's size. The first epoch made the tuned straight path worse, it never recovered, and the loop never scores the starting point.
  - A 64×2 branch learns more slowly (45 epochs to its best when trained alone, against 11 for 256×2), which gives early stopping even more time to quit first.
  - To count, it would have needed to get below 1.171, and every extra try on the validation year flatters the winner a little more. The fine-tuning settings above are the levers worth testing if this comes back.

**Seeds and the test year: MLP 64×2 beats the linear model, modestly** (`notebooks/04_mlp.ipynb`; saved as `models/mlp.pt`).

| Test year | Seeds | MAE: mean (range) | RMSE: mean (range) |
|---|---|---|---|
| Linear | 0, 1 | 1.238 (1.230–1.245) | 1.720 (1.715–1.724) |
| MLP 64×2 | 0, 1, 2 | 1.211 (1.202–1.227) | 1.672 (1.657–1.683) |

- **2% lower MAE and 3% lower RMSE on average, and every MLP seed beats every linear seed on both.** On MAE the ranges nearly touch (1.227 against 1.230), so the gain is real but small, as the size sweep suggested.
- **The saved model is seed 0, picked on validation (1.191); its test MAE is 1.202.** The other seeds scored 1.213 and 1.214 on validation, so seed 0's validation score was partly luck (the winner's curse). We quote the mean and range, not the single best seed.
- **The linear model also depends on its seed** (test 1.230 against 1.245), which I hadn't expected. It has one best answer, but early stopping halts before reaching it: seed 1 stopped at epoch 36 (best 26), against 63 (best 53) for seed 0.
- **Where the gain shows up isn't stable from year to year.** On the test year the MLP gains from 01:00 to 07:00 UTC (0.04 to 0.15 °C) and is slightly worse in the afternoon. On the validation year it gained most in the afternoon. The overall gain held across the two years; the hours it came from didn't.
- **It's mostly a winter gain** (1.12 °C against 1.23; within 0.01 in the other seasons), which fits stage 1's finding that winter days are the least alike. It's still worse at 00:00 (0.25 against 0.20). The bias is small (−0.02 to +0.05 °C across seeds).

**M5: more inputs. Windows now carry several columns side by side** (`make_windows` in `src/trento_forecast/windows.py`).
- **The input is (origin, hour, column): all columns over the same 168 hours.** Position j means "168 − j hours before the origin" in every column, so humidity and temperature from the same hour sit together. A test fills each column with numbers that encode both row and column, so a shift between columns would show up.
- **The answer is temperature only.** Humidity and pressure are there to help predict temperature; we don't forecast them.
- **A missing value in another column only counts if it falls in the input hours.** In the answer hours only temperature is used, so a gap in humidity there doesn't affect training.
- **One series still works as before** and gives the same numbers (a test checks this), so notebooks 03 and 04 run unchanged.

**Calendar inputs: hour of day and day of year of the origin, each as sine and cosine** (`calendar_features` in `src/trento_forecast/features.py`).
- **On a circle, so the ends meet.** As plain numbers, 23:00 and 00:00 would sit 23 apart, and 31 December and 1 January 364 apart. As points on a circle they're one step apart, like any other neighbours. Both sine and cosine are needed: sine alone gives 03:00 and 09:00 the same value.
- **Once per forecast, for the origin, not once per input hour.** The 168 input hours always sit at the same distance before the origin, so the origin's time fixes all of theirs. A time for every hour would add 672 numbers carrying nothing new.
- **Day of year is divided by that year's own length (365 or 366).** Every year then goes exactly once round. Our first version divided by 365.25, and a test caught the result: 31 December was 1.25 day-steps from 1 January in ordinary years and 0.25 in leap years.
- **UTC, like everything else.** A timestamp in another timezone is refused, since its "hour 0" would be a different hour.
- **What to expect:** validation and test forecasts all start at midnight, so the hour pair is the same (sin 0, cos 1) for every scored forecast. It can only help through training, which uses all 24 start hours. Any gain from the calendar will probably come mostly from day of year, which tells the model how long the day is and so how strong the afternoon sun can get.

**One recipe builds the model input, for training and forecasting alike** (`InputSpec` in `src/trento_forecast/features.py`).
- **What it holds:** the input columns in order, one scaler per column fitted on the training years, and whether the 4 calendar numbers are added. It will be saved in the checkpoint, so a forecast uses exactly the recipe the model was trained with.
- **Why one place:** if training and forecasting each had their own "scale, cut, flatten" code, a change to one (a column order, a scaler) would make the model read the wrong number in some slot without any error. That's training-serving skew. A test builds the same origin from the full table (training) and from the history alone (forecasting) and requires identical numbers, calendar included.
- **Layout of one input:** hour by hour, oldest first, each hour's columns side by side (temperature, humidity, pressure), then the 4 calendar numbers. Any fixed order works for a fully connected layer, since each slot gets its own weight. A test pins the order. Flattening column by column instead, or taking the calendar from the last input hour instead of the origin, each made a test fail when tried on purpose.
- **Temperature must be one of the inputs.** Every input set we compare keeps it, and its scaler is the one that turns forecasts back into °C.
- **Input set A gives exactly the stage 2 inputs** (a test checks), so comparing A, B and C compares inputs, not pipelines.
- **On the real data:** the scalers are temperature 14.21 / 7.84, humidity 73.42 / 15.73, pressure 993.93 / 7.38. Set C has 508 inputs per forecast, and the training set is 69,937 × 508 (284 MB as float64), built in about a second.

**Networks take their input size from the recipe, and checkpoints store the recipe** (`networks.py`, `checkpoint.py`).
- **`n_inputs` replaces `input_len` in the networks.** It used to mean both "hours in the window" and "numbers into the first layer", which were the same (168) while temperature was the only input. With three columns and the calendar they differ (168 hours, 508 numbers). The window length now lives in the recipe (`InputSpec.input_len`), and the networks only know how many numbers come in. The default is still 168, so stage 2 code runs unchanged.
- **The checkpoint saves the whole recipe:** columns in order, one scaler per column, calendar on or off. A forecast rebuilds exactly the input the model was trained on from the file alone.
- **Saving checks that the network and recipe agree on the size,** and stops with a clear message if not. Otherwise the mistake would only show up later, as a shape error at the first forecast.
- **Stage 2 checkpoints still load,** as input set A (temperature only, one scaler, no calendar). `models/linear.pt` and `models/mlp.pt` still give test MAE 1.230 and 1.202, the same as before. Code that passes a single scaler, as notebooks 03 and 04 do, is treated the same way.

**The forecaster builds its input through the same recipe as training** (`NeuralForecaster` in `src/trento_forecast/neural_forecaster.py`).
- **At forecast time:** take the last 168 hours of the model's columns, check they're consecutive UTC hours with no missing values, build the input with `spec.inputs()` (the function training uses), run the network, and turn only temperature back into °C.
- **Tests, now with three columns and the calendar:** the forecaster and the training path give the same forecast for origins at midnight, at 07:00 and on the last full day; changing humidity or pressure inside the last week changes the forecast, and changing them before it doesn't; a missing column or a missing humidity value is refused; a set C model survives saving and loading; it runs in the evaluator.
- **Broken on purpose:** shifting the forecaster's week back one hour made 4 tests fail. Turning forecasts back into °C with the humidity scaler instead of temperature's made 2 fail.
- **Stage 2 results unchanged:** `models/linear.pt` and `models/mlp.pt` still score test MAE 1.230 and 1.202.

**M5 experiment rules, set before any run** (`notebooks/05_inputs.ipynb`).
- **Three seeds for every MLP setting, compared by their average.** With set A, MLP 64×2 scored 1.191, 1.214 and 1.213 on validation for seeds 0, 1 and 2: the seed alone moved it by 0.023, more than our 0.02 threshold. Seed 0 was also the lucky one, so set A's bar is its seed average, not 1.191. The same seed doesn't pair runs across networks of different sizes either, since their starting weights differ.
- **Order:** MLP 64×2 and the linear model on sets A (temperature), B (+ humidity, pressure) and C (B + calendar). Pick the best set by seed average. Then try widths 32 and 128 (depth 2) on it, one step further if an end of the range wins, and 32×2 on set A so A isn't stuck with a size that might not suit it. Then the test year, once, for the final pick next to set A.
- **To count, a change must beat the current best by more than about 0.02 validation MAE (seed averages); ties go to the simpler choice.**
- **The linear model also gets its exact least-squares answer** for each set, so comparing sets isn't confused with where gradient descent happened to stop. Set C's inputs are a little more near-duplicate than A's (condition number 726 against 511; pressure's hour-to-hour correlation is 0.998).
- **Bias is reported for every setting.** Day of year lets a model learn a fixed level for each date, as climatology did, and climatology ran 1.13 °C cold on the test year. The validation year (14.58 °C) is only 0.37 °C warmer than the training years (14.21), so validation can't fully reveal this; the test year (15.39) can.

**Known limitation: ERA5's last input hours have seen observations from after the origin.** ERA5 fits its weather model to observations over 12-hour windows, 09–21 UTC and 21–09 UTC. Our last three input hours (21:00–23:00) fall in a window that uses observations up to 09:00 on the forecast day. Every model since stage 1 gets this, baselines included, so all test scores are somewhat better than live use would give. Pressure may gain more from it than temperature. A possible check, not done yet: end the inputs at 20:00 UTC (the last hour of the earlier window) and see whether the new inputs' gain shrinks.

**M5 on the validation year: the new inputs help the linear model, not the MLP** (`notebooks/05_inputs.ipynb`, parts 1 and 2).

| Validation MAE | A: temperature | B: + humidity, pressure | C: B + calendar |
|---|---|---|---|
| Linear, least squares | 1.242 | 1.210 | **1.163** |
| Linear, gradient descent (seed 0) | 1.249 | 1.237 | 1.193 |
| MLP 64×2, mean of 3 seeds (range) | 1.206 (1.191–1.214) | 1.225 (1.224–1.227) | 1.202 (1.183–1.227) |

- **Linear least squares improves with every set.** Humidity and pressure take 0.032 off, the calendar another 0.047. The afternoon (11:00 to 15:00 UTC) falls from 1.638 to 1.506. Bias stays within ±0.013 °C.
- **The MLP gains in the afternoon and loses the early hours.** On B and C its afternoon error drops by about 0.08 to 0.09, but its 00:00 error rises from 0.29 to 0.54 (linear C: 0.165). Its best epochs fall from 18–45 to 5–16. At the best epoch, training and validation loss are close (0.039 and 0.040 for C), so this isn't memorising. Copying the last hour is learned slowly, and early stopping ends training first. Gradient descent on the linear model shows the same thing: it stops 0.03 short of the exact answer, with 0.24 at 00:00.
- **Set A reproduces notebook 04 exactly** (1.191, 1.214, 1.213 for seeds 0, 1, 2), which checks the new input code on real data.

**Follow-ups aimed at the early hours (set C):**

| Validation MAE | Mean (range) | 00:00 | 11:00–15:00 |
|---|---|---|---|
| Linear, least squares | 1.163 | 0.165 | 1.506 |
| MLP 64×2, learning rate 0.0003 | 1.183 (1.178–1.189) | 0.483 | 1.436 |
| MLP 64×2, learning rate 0.003 | 1.230 (1.229–1.231) | 0.513 | 1.503 |
| Stagewise: linear C frozen, MLP 64×2 on its mistakes | 1.151 (1.145–1.153) | 0.191 | 1.474 |

- **The learning rate (0.001, Adam's default, never tuned) isn't the missing piece.** On the linear model, 0.003 and 0.01 didn't get gradient descent to the exact answer (1.203 and 1.398). For the MLP, 0.0003 trained longer and helped by 0.019, just under the 0.02 bar, so set A wasn't rerun at it; it still lost the early hours.
- **Stagewise** trains in two stages: linear C solved exactly and frozen, then an MLP trained on what it gets wrong (actual minus linear forecast); the forecast is the sum. The linear part keeps the early hours, and the MLP trims the afternoon. Unlike the joint skip connection in notebook 04, the linear part is finished before the MLP starts, so the MLP can't take over the copying and nothing disturbs the linear part. All three seeds beat linear C, but by 0.012 on average, under 0.02, and the correction peaked after 1 to 3 epochs: little pattern is left in linear C's mistakes.
- **Pick, by the rule set before the runs: linear C, least squares.** No network beat it by more than 0.02, and it's the simplest model (12,216 weights, one exact answer, no seed). Stagewise is scored on the test year as the runner-up, without changing the pick.

**Checkpoints store plain numbers only.** Saving linear C failed to reload: its validation score was a numpy number, and `torch.load(weights_only=True)` refuses anything but plain data. `save_checkpoint` now converts the score and epoch to plain `float` and `int`, and a test covers it.

**M5 on the test year: linear C is the new bar, MAE 1.180** (`notebooks/05_inputs.ipynb`, part 3; saved as `models/linear_c.pt`).

| Test year | MAE | RMSE | Bias |
|---|---|---|---|
| Shifted seasonal naive | 1.338 | 1.866 | +0.004 |
| Linear A, least squares | 1.224 | 1.706 | −0.019 |
| MLP 64×2 on set A, old bar (3 seeds) | 1.211 (1.202–1.227) | 1.672 | +0.024 |
| **Linear C, least squares** | **1.180** | **1.615** | −0.181 |
| Stagewise C, runner-up (3 seeds) | 1.176 (1.147–1.205) | 1.615 | −0.135 |

- **0.031 below the MLP's average and 12% below shifted seasonal naive**, better on 57% of days. Better at 00:00 and in the afternoon, and in spring, summer and autumn; worse in winter (1.243 against 1.149). On the 37 days with the biggest day-to-day change, 2.047 against 2.148.
- **Stagewise's validation lead didn't hold** (seeds 1.147 to 1.205 around linear C's 1.180), so keeping the pick fixed was right.
- **The improvement came from inputs, not from a bigger network.** Linear least squares went from 1.224 (temperature only) to 1.180, and no network we tried beat the plain linear model on these inputs.

**The calendar's gain belonged to the validation year.** Diagnostic after the pick, on linear least squares:

| | Validation MAE | Test MAE | Test bias | Summer bias |
|---|---|---|---|---|
| A: temperature | 1.242 | 1.224 | −0.019 | −0.148 |
| B: + humidity, pressure | 1.210 | 1.181 | −0.031 | −0.173 |
| C: B + calendar | 1.163 | 1.180 | −0.181 | −0.385 |
| A + calendar | 1.199 | 1.220 | −0.148 | −0.344 |

- **Humidity and pressure hold up:** 0.043 better on test, 0.032 on validation, no added bias.
- **The calendar doesn't:** 0.047 better on validation, 0.001 on test, and it adds a cold bias (worst in summer). In linear C the day-of-year pair adds a yearly wave of about ±1.6 °C at 13:00. That mixes a stable pattern (summer afternoons warm more) with "the usual temperature for this date" in 2016 to 2024. The test summer was 1.6 to 2.4 °C warmer than those summers; the validation year was only 0.37 °C warmer than the training years overall, too little to show it. We named this risk before the runs, and reporting bias for every setting is what caught it.
- **We keep the pick and its number (1.180)**: switching to B now would be choosing on the test year. For the next model: drop the calendar or make it relative to recent temperatures (scale each window by its own recent level), and validate on several years, not one.

**Learning curve: more data would help the networks, not the linear model** (`notebooks/06_more_data.ipynb`; set B inputs, no calendar, validation year only).

| Validation MAE | 2 years | 4 years | 8 years |
|---|---|---|---|
| Linear, least squares | 1.244 | 1.217 | 1.210 |
| MLP 64×2 (3 seeds) | 1.442 | 1.290 | 1.225 |
| MLP 256×2 (3 seeds) | 1.474 | 1.324 | 1.255 |

- Trained on the most recent 2, 4 and all 8 training years, each with its own scalers. No calendar, because it learns a level from whichever years are included.
- **Linear has nearly flattened** (+0.007 from 4 to 8 years). **The MLPs are still improving** (+0.065 and +0.069), and MLP 64×2's gap to linear shrinks from 0.198 to 0.073 to 0.015. At 2 years the MLP memorises (validation loss 0.064 against 0.045 in training); at 8 years the two are equal.
- The bigger MLP doesn't gain more from extra data in this range (about 0.03 behind 64×2 throughout).
- Going further back means cooler years, which is another reason to keep inputs free of absolute levels.

**Longer history: from 1979-11-01, in its own file** (`data/raw/trento_hourly_utc_1979.csv`, `scripts/download_data.py --start 1979-11-01 --out ...`).

- **Why 1979:** the source we use (`era5_seamless`) goes back to 1950, but 1979 is when ERA5 starts taking in satellite observations. ECMWF reports that ERA5's quality over Europe holds up reasonably well before then, but it's lower and less even, so starting at 1979 keeps every year the same kind of data. If older years hurt, we couldn't tell whether it was the climate or the data. Starting in November keeps every year running November to October, like the splits.
- **A separate file:** the split trains on everything before the validation year, so replacing `trento_hourly_utc.csv` would quietly change the results of notebooks 03 to 05.
- **Checks:** 412,008 hours, none missing or duplicated, no empty values. The overlapping 87,648 hours (2016-11 to 2026-10) are identical to the current file in all three columns, so the validation and test years haven't changed.
- **The climate drifts a lot over this period.** The yearly mean (November to October) rose from about 11.9 °C in the 1980s to 14.6 °C in the 2020s, a trend of 0.65 °C per decade over 1980 to 2024. That's at the high end of published estimates for the Alps (Copernicus gives 0.5 to 1 °C per decade for parts of central Europe including the Alps). The first training year is 4.4 °C cooler than the test year. Any input that carries an absolute level (the calendar, or one scaler fitted on all years) will learn an average of that drift.

**Validation over three years, rolling origin** (`yearly_folds` in `windows.py`).

- **What:** three folds. Each validates on one November-to-October year and trains on everything before it: 2022-23, 2023-24 and 2024-25. Settings are chosen on the average over the three years, which is 1,096 forecasts instead of 365. The test year stays the same and is still opened once.
- **Why:** one year gave 365 forecasts from a single kind of year. In M5 the calendar looked good on the validation year and didn't hold up on the warm test year. Moving the cut-off forward and checking again is the usual way to test a forecasting choice on several periods without training on the future. Forecasting surveys cite Tashman (2000) and Bergmeir & Benítez (2012) for it, and GraphCast trained one model per test year on the data before it. The first fold's year (mean 15.16 °C) is the warmest before the test year, so a choice that only works in an average year should show up.
- **Why not just a longer fixed validation period:** that would take the most recent, most test-like years out of training. With rolling folds every year still trains the later folds.
- **The last fold is exactly the old split** (train up to 2024-10, validate 2024-25), so its model is the one scored on the test year, and test results stay comparable with the 1.180 bar.
- **Cost:** three trainings per setting. On the 1979 data that's 377k, 386k and 394k training windows.
- **Numbers from now on aren't comparable with earlier validation numbers**, which were one year and 8 training years. The test year is the common ground.

**Learning curve on the long history: train on all years from 1979** (`notebooks/07_long_history.ipynb`; set B, no calendar, three rolling folds, MLP averaged over 3 seeds).

| Mean validation MAE, 3 folds | 8 years | 16 | 24 | 32 | all (43–45) |
|---|---|---|---|---|---|
| Linear, least squares | 1.260 | 1.259 | 1.256 | 1.256 | 1.257 |
| MLP 64×2 | 1.307 | 1.249 | 1.217 | 1.191 | 1.174 |

- The MLP improves at every step in every fold. The gains shrink (0.058, 0.032, 0.026, 0.017), and the last one is below 0.02 on average but doesn't go the wrong way in any fold. The linear model is flat.
- With all the years, the MLP beats the linear model in every fold (by 0.037, 0.098 and 0.112). With 8 years it was behind, so M5's "linear beats the MLP" was mostly a shortage of data.
- The folds differ in difficulty (2023-24 is about 0.1 harder) by more than the settings differ, which is why settings are compared within each fold.
- Older, cooler years add only a small cold drift to the linear model (bias −0.012 to −0.034). The MLP's bias is dominated by seed noise.
- Using all the years matches how the ERA5-trained weather models are trained: GraphCast and FourCastNet both start in 1979. One MLP run now takes 2 to 4 minutes on the CPU.

**NHITS setup** (`src/trento_forecast/nhits.py`, neuralforecast 3.4.0 as the optional extra `nhits`).

- **Optional extra, not a core dependency:** neuralforecast pulls in about 960 MB (Lightning, ray, optuna). The rest of the project, the Docker image and CI don't need it. The tests for it skip themselves when it isn't installed.
- **Paper settings, kept as they are** (Challu et al., AAAI 2023, section 4 and table A3): 3 stacks of one block, max pooling, linear interpolation, Adam at 0.001 halved three times, MAE loss, 256 windows per step, a fixed number of steps. The paper also searched pooling sizes and downsampling ratios (20 tries); we don't have the time, so we use the library's defaults for those.
- **Changes from the paper, and why:**
  - Deeper blocks than the paper, found after the runs had started. We use neuralforecast's default `mlp_units`, which gives each block input→512 and then three 512→512 layers with ReLU, against the paper's two layers of 512. The library's docstring suggests one entry per stack, but its code gives every block the whole list. We kept it because it's what the library and its tutorials run, and the pilot that chose the step count used it. That's 3.16 million weights in total. The paper's 2-layer blocks are an untested difference.
  - Humidity and pressure as past-only inputs, because they helped in M5. The paper used each series' own history only.
  - No calendar, because of what it did in M5.
  - 168 hours of input instead of 5 × horizon (120), so NHITS sees the same week as the MLP. 336 is tried later.
- **Two kinds of scaling to compare:** one mean and spread per column from the training years (as in the paper and our InputSpec), or each window scaled by its own input hours (RevIN, Kim et al. 2022; neuralforecast's `scaler_type="standard"`). The second is meant for series whose level drifts, and ours warmed 0.65 °C per decade.
- **No early stopping:** the paper doesn't use it for NHITS, and the library's early stopping halts training but keeps the last weights, not the best. The number of steps is chosen from a pilot loss curve on fold 3 instead.
- **Same rules as our own pipeline, checked by tests:**
  - Training windows end before the validation year: changing the validation hours leaves the trained weights identical.
  - No forecast reads the hours it predicts.
  - Day-by-day validation forecasts equal one-at-a-time `Forecaster` calls.
- **One small difference from the MLP:** the library's validation loss uses every hourly origin in the year. Our validation scores, like the MLP's, use the 365 midnight origins, computed with `forecast_days`.

**NHITS results: global scaling, one week of input, and a tie with the MLP** (`notebooks/08_nhits.ipynb`; 5,000 steps, three folds, three seeds).

| Mean validation MAE | 2022-23 | 2023-24 | 2024-25 | 3-fold mean |
|---|---|---|---|---|
| NHITS, global scaling, 168 h | 1.223 | 1.224 | 1.091 | 1.179 |
| NHITS, per-window scaling, 168 h | 1.208 | 1.262 | 1.124 | 1.198 |
| NHITS, global scaling, 336 h | 1.242 | 1.315 | 1.110 | 1.223 |
| MLP 64×2 (notebook 07) | 1.197 | 1.231 | 1.095 | 1.174 |
| Linear (notebook 07) | 1.234 | 1.329 | 1.207 | 1.257 |

- **5,000 steps, not the paper's 1,000.** The pilot (fold 3, seed 0) was at 1.168 after 1,000 steps and about 1.08 to 1.09 from 3,500 on.
- **Global scaling.** Per-window was worse on average by 0.019, so it didn't reach the 0.02 it needed, and it was worse in two of the three years. The warming trend is small next to the swings within one week, and the input week's level carries the season, which per-window scaling removes. That last part is a likely reason, not a tested one.
- **168 hours of input.** 336 was worse in all three years (by 0.043 on average) and less stable across seeds.
- **NHITS ties MLP 64×2** (1.179 against 1.174). Under the 0.02 rule the simpler model wins, so the MLP stays the network to beat: 38,040 weights against 3.16 million, and 1.5 to 4.5 minutes per run on the CPU against 6 to 9.

**MLP size: 64×2 stays** (`notebooks/09_bigger_mlp.ipynb`; all years, set B, three folds, three seeds).

| Mean validation MAE | 2022-23 | 2023-24 | 2024-25 | 3-fold mean | Kept epoch |
|---|---|---|---|---|---|
| 64×2 (38,040 weights) | 1.197 | 1.231 | 1.095 | 1.174 | 7–34 |
| 128×2 (84,248) | 1.204 | 1.270 | 1.121 | 1.198 | 4–11 |
| 256×2 (201,240) | 1.228 | 1.295 | 1.134 | 1.219 | 2–5 |

- Bigger was worse in every year, so the size question is settled the same way as in notebook 06, now with 45 years.
- Bigger networks memorise within a few epochs. By the last epoch run, 256×2's training loss was 0.026 against 0.047 on validation; 64×2's was 0.036 against 0.039.
- The 64×2 rerun matched notebook 07 to three decimals, so training is repeatable with the same seed.
- Not tried: dropout or weight decay, which might let a bigger network help. Listed as a next step.

**Longer horizons: the 24-hour target stays, and each horizon gets its own training** (`notebooks/10_horizons.ipynb`; linear to 168 hours, MLP 64×2 to 72 hours, same origins for every model).

| Mean validation MAE by day ahead | 1 | 2 | 3 | 5 | 7 |
|---|---|---|---|---|---|
| Linear | 1.257 | 1.848 | 2.151 | 2.475 | 2.655 |
| MLP 64×2, trained to 72 h | 1.236 | 1.735 | 2.030 | | |
| Yesterday repeated | 1.641 | 2.178 | 2.511 | 2.854 | 3.011 |
| Climatology (30 years, 61-day window) | 2.751 | 2.750 | 2.751 | 2.746 | 2.754 |

- **Climatology reference:** the mean for each date and hour over the last 30 training years, smoothed over ±30 days with linearly falling weights. This follows WeatherBench 2's climatology (Rasp et al. 2024). Skill is 1 − MAE / MAE(climatology).
- The linear model's skill falls from 0.54 on day 1 to 0.22 on day 3 and 0.04 on day 7. Yesterday repeated is worse than climatology from day 5. One location's past says little about weather several days out.
- The MLP beats the linear model on days 2 and 3 by 0.11 to 0.12.
- Training the MLP to 72 hours made its first day worse: 1.236, against 1.174 when trained to 24 hours. Most of the loss is in the first hours (0.54 °C one hour ahead, against 0.18 for the linear model). A likely reason, not tested: the much larger day-3 squared errors dominate the shared layers' training. So a 24-hour forecast keeps its own 24-hour model.

**NHITS at 72 hours: ties the MLP once trained for the right length** (`notebooks/11_nhits_72h.ipynb`; same origins as notebook 10, global scaling, 168 hours of input, three seeds).

| Mean validation MAE | Day 1 | Day 2 | Day 3 | All 72 h |
|---|---|---|---|---|
| Linear | 1.257 | 1.848 | 2.151 | 1.752 |
| MLP 64×2, trained to 72 h | 1.236 | 1.735 | 2.030 | 1.667 |
| NHITS, 5,000 steps | 1.222 | 1.895 | 2.257 | 1.791 |
| NHITS, 2,000 steps | 1.176 | 1.750 | 2.071 | 1.666 |

- **5,000 steps overtrained at 72 hours.** Every run's validation score was best between steps 1,700 and 2,700 (the library's score, every hourly origin: 1.648 at the best step against 1.781 at step 5,000). The 5,000 came from the 24-hour pilot, which was best at step 3,800.
- **The 2,000-step rerun was read off those curves.** That uses the validation year to pick the step count, the same advantage early stopping gives the MLP, so both scores are slightly optimistic in the same way.
- **Over 72 hours it's a tie** (1.666 against 1.667, and within 0.013 in each year). NHITS is better on day 1 by 0.06 (0.21 against 0.54 one hour ahead). The MLP is better on day 3 by 0.04.
- **NHITS kept its day-1 accuracy at the longer horizon** (1.176, against 1.179 for its 24-hour version). The MLP lost 0.06. Likely reasons, not tested: NHITS starts each forecast from the last observed value, and it trains on absolute rather than squared errors.
- **No change to the 24-hour pick.** NHITS and the MLP tie there, and the MLP is simpler. Combining them for a multi-day forecast (NHITS early, the MLP later) is a next step.

### Is a gap real? A significance test, and averaging forecasts (notebook 12)

Until now a gap under 0.02 was called a tie. That threshold came from seed noise: the same model's score moved by 0.023 between seeds. But nothing measured the other source of noise, which days happened to fall in the validation years. Notebooks 08 and 09 had only kept averages, so MLP 64×2 and NHITS were retrained at 24 hours, with the same code and seeds, and this time every day's forecast was saved. All 18 runs reproduced the earlier scores to four decimals.

**The test: a paired block bootstrap over forecast days.**
- For each day, take one model's error (mean over 24 hours and over seeds) minus the other's. Both models forecast the same days, so weather that hurts both cancels out.
- Redraw the days within each validation year in 7-day blocks, 10,000 times, and average the three years. That gives 10,000 "other possible validation periods".
- A gap is real if the middle 95% of the redrawn gaps excludes zero. A change is worth making only if it's also at least 0.02, the old rule, now used as "worth the extra complexity".
- This follows recent weather-ML papers that compare models on WeatherBench 2 (7-day blocks, 10,000 resamples). The Diebold–Mariano test, the econometrics standard, is a cross-check, with Newey–West errors over 7 days. Both are fixed in the notebook before the results.

| Comparison (3-year mean) | Gap (°C) | 95% interval | Real? |
|---|---|---|---|
| NHITS − MLP 64×2 | +0.005 | −0.013 to +0.025 | no (DM p = 0.59) |
| Linear − MLP 64×2 | +0.083 | +0.056 to +0.109 | yes |
| Two MLPs averaged − MLP 64×2 | −0.030 | −0.032 to −0.027 | yes, and over 0.02 |
| MLP + NHITS averaged − MLP 64×2 | −0.036 | −0.046 to −0.026 | yes, and over 0.02 |
| MLP + NHITS averaged − two MLPs averaged | −0.006 | −0.016 to +0.003 | no (DM p = 0.20) |

- **The MLP–NHITS tie is real.** The linear row shows the test does detect a gap of that kind of size.
- **Averaging two forecasts gains about 0.03, and nearly all of it comes from averaging, not from mixing model types.** Two runs of the same MLP averaged (seeds 0+1, 1+2, 2+0) score 1.144. MLP + NHITS (seeds paired) scores 1.138. The 0.006 between them isn't real, although the mix was ahead in 90% of the redraws and in two of the three years. Averaging works because part of each run's error is random, from its seed, and the average cancels some of it.
- **Our tables have understated what the MLP can do.** "Mean over three seeds" scores one run at a time. Averaging the runs' forecasts is a better model, at the cost of training it more than once.
- **NHITS and the MLP are good at different hours.** NHITS is better for roughly the first 10 hours (0.19 against 0.36 one hour ahead), the MLP from about hour 12. That's why a mix might add a little, but here it isn't measurable.
- **The blocks made no difference.** The daily *errors* are linked from day to day, but the daily *differences* between models aren't (correlation −0.02 between neighbouring days): pairing cancels the shared weather. The interval is 0.038 wide for blocks of 1 to 14 days.
- **Consequence, by the existing rules** (real and over 0.02; a tie goes to the simpler option): averaging MLP runs beats one MLP, and adding NHITS isn't needed. It also keeps the 960 MB NHITS extra out of the image.
- **How many runs: two.** Checked afterwards (picked after seeing the results above, on validation only): three runs averaged score 1.134, against 1.144 for two. Each run helps less than the one before (0.030, then 0.010). The 0.010 is real (−0.011 to −0.009) but under the 0.02 bar.

### Dropout on the MLP (notebook 13)

Dropout switches off a random share of the hidden units at each training step (Srivastava et al., JMLR 2014), so the network can't lean on any one unit to recall a training window. It's off when forecasting. Tried at 0.1 and 0.3 on 64×2 (our pick) and 256×2 (the one that memorised in notebook 09), three folds and three seeds as before. Rule fixed before the runs: replace plain 64×2 only if 0.02 better.

| MLP | No dropout | 0.1 | 0.3 |
|---|---|---|---|
| 64×2 | **1.174** | 1.238 | 1.299 |
| 256×2 | 1.219 | 1.201 | 1.210 |

- **256×2 gains a little:** 0.018 at dropout 0.1, in all three years. Early stopping keeps later epochs (about 8 instead of 4), and its training loss no longer falls below the validation loss, so dropout does slow the memorising.
- **64×2 loses in every year.** It wasn't memorising much, so dropout only took away capacity.
- **Decision: no dropout.** The best setting is still 0.027 worse than plain 64×2. Two rates is a coarse search, but the effect is small next to averaging runs (0.03).

### The test year, opened once (notebook 14)

**Final pick, fixed before the run: two MLP 64×2 runs averaged (seeds 0 and 1).** Every trained model is fitted as in validation fold 3 (train 1979-11 to 2024-10, early stopping on 2024-25), and the retrained MLPs reproduce notebook 12's validation forecasts exactly. The others are scored for context, not to re-pick.

| Test year, 365 forecasts | MAE (°C) | RMSE | Bias |
|---|---|---|---|
| **Two MLPs averaged (final pick)** | **1.085** | 1.483 | −0.03 |
| MLP 64×2 (mean of 3 runs) | 1.116 | 1.518 | −0.02 |
| NHITS (mean of 3 runs) | 1.124 | 1.574 | −0.03 |
| Linear (least squares, all years) | 1.177 | 1.642 | −0.05 |
| Shifted seasonal naive | 1.338 | 1.866 | 0.00 |
| Seasonal naive | 1.561 | 2.111 | 0.00 |
| Persistence | 2.654 | 3.384 | −1.40 |
| Climatology (30 years) | 3.010 | 3.566 | −2.12 |

- **0.095 better than the old bar (linear C, 1.180) and 19% better than the best baseline.** Same order as on validation.
- **No warm-year bias in the trained models** (−0.05 to −0.02). The 30-year climatology runs 2.1 °C cold because of the warming trend, worse than the 9-year version (2.52), so it's a weak reference here and skill scores against it would flatter every model.
- **NHITS is best for roughly the first eight hours** (0.18 one hour ahead against 0.31), the averaged MLP after that, as on validation.
- **Served by the forecast command.** `AveragedForecaster` (in `neural_forecaster.py`) wraps several saved models and returns the hour-by-hour mean, under the same contract as one model, so the evaluator and the command need no special case. `--model` takes several checkpoints and defaults to `models/mlp64_seed0.pt models/mlp64_seed1.pt`. The default lives in the command, not in a Docker `CMD`, because Docker replaces a `CMD` whole as soon as any argument is given: `docker run ... --origin 2026-10-30` used to drop the model and fail. Notebook 14 saves the pair and runs it through the evaluator on the test year to check it reproduces the scored forecasts.
- **Saved as scored, not retrained on everything.** The served models are trained to 2024-10 and early-stopped on 2024-25, exactly what the test year scored. Retraining on all years up to 2026-10 would add two years of data (under 5%), but the served model would then be one nobody scored. The average refuses origins up to 2025-10-31 23:00, the latest of its members' cut-offs.

## Running it elsewhere (ops)

**A forecast command: `python -m trento_forecast.forecast --model models/linear_c.pt [--origin 2026-10-30]`.** It loads a saved model and the weather CSV and prints 24 hours as CSV. Without `--origin` it forecasts the day after the data ends, the only day whose answer isn't in the file. It reuses `NeuralForecaster`'s checks (no starts inside the model's own data, no gaps or missing values) and adds two: the start must be 00:00 UTC, the only start we've scored, and the data must reach the hour before it. Without the second check, a start past the end of the file would quietly forecast from the wrong hour. A test changes every row after the start and checks that the forecast doesn't move.

**It reads a file, not live data.** The models learned from ERA5, which only arrives about 5 days late (ERA5T, the preliminary version; the final version follows 2 to 3 months later). Live inputs would have to come from Open-Meteo's forecast models, whose values differ slightly from ERA5's, so the inputs would shift. Reading the same file also means the container must reproduce the notebooks' numbers exactly, which is how the image is checked. Live inputs, and scoring deployed forecasts once ERA5 catches up, are next steps.

**On Linux, torch comes from PyTorch's CPU-only index.** PyPI's Linux torch brings NVIDIA's GPU libraries: 2.45 GB of compressed downloads in the old lockfile, for a project that never uses a GPU. A source in `pyproject.toml` (the setup in uv's PyTorch guide) sends Linux to `download.pytorch.org/whl/cpu`. A platform marker leaves Windows and macOS on PyPI, which already serves CPU builds there, so the laptop keeps the exact torch wheel (same hash) that produced every result.

**Docker image: code and environment inside, data and models mounted.** The layout follows uv's Docker guide and Docker's best-practice page:
- the base image is `python:3.12.13-slim-trixie`, the same Python as the laptop, pinned by tag;
- uv is pinned to the version that wrote the lockfile;
- packages are installed from `uv.lock` in their own layer before the code is copied, so a code change rebuilds a 100 kB layer, not the 1.5 GB of packages;
- `--locked` stops the build if the lockfile is stale;
- there are no dev packages and no NHITS extra;
- it runs as an ordinary user, not root;
- `.dockerignore` is an allowlist (`pyproject.toml`, `uv.lock`, `src/` only), so nothing else can reach the image by accident.

| Check | Result |
|---|---|
| Forecast from the container vs the laptop (linear C, 2026-11-01) | identical, all 24 values |
| Image, unpacked | about 1.75 GB: packages 1.56 GB (torch 809 MB), Debian + Python 134 MB, uv 53 MB |
| Image, compressed (what a registry upload sends) | 486 MB |

The packages also include what only the notebooks use: ipykernel and its tools, matplotlib and statsmodels, roughly 300 MB in all. Moving them to a separate dependency group would shrink the image; not done yet.

**Tests run on GitHub Actions on every push and pull request** (`.github/workflows/tests.yml`, following uv's GitHub Actions guide).
- **Same environment as the lockfile:** uv 0.12.0 (the version that wrote `uv.lock`), Python from `.python-version`, `uv sync --locked` so a stale lockfile fails the run instead of being quietly re-resolved. On Linux, torch comes from the CPU-only index, as in the Docker image.
- **NHITS tests included:** `--all-extras` installs neuralforecast, so its wrapper tests run in CI; on a machine without the extra they skip.
- **Locked down:** the job's token can only read the repo, it isn't left in the checkout, and both actions are pinned to a commit rather than a tag, because a tag can later be moved to different code.
