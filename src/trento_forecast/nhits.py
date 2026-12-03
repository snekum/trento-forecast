"""NHITS (Challu et al., AAAI 2023) through neuralforecast, wired into this
project's data, folds and Forecaster contract.

neuralforecast is an optional extra (`uv sync --extra nhits`): it pulls in
about 960 MB (Lightning, ray, optuna), which the rest of the project, the
Docker image and CI don't need.

Settings follow the paper's long-horizon experiments (section 4, appendix
table A3) unless a comment says why not: 3 stacks of one block, max pooling,
linear interpolation, Adam at 1e-3 halved three times, MAE loss, 256 windows
per step, and a fixed number of steps with no early stopping. One difference:
each block's MLP is neuralforecast's default, which is deeper than the
paper's two layers of 512 (see build_nhits). Fixed steps also sidestep a library detail: its early
stopping halts training but doesn't bring back the best weights.
"""

from dataclasses import dataclass
import logging
import warnings

import numpy as np
import pandas as pd

from trento_forecast.evaluation import check_hourly_utc
from trento_forecast.features import InputSpec
from trento_forecast.interface import HORIZON, TARGET

try:
    from neuralforecast import NeuralForecast
    from neuralforecast.losses.pytorch import MAE
    from neuralforecast.models import NHITS
except ImportError as e:  # pragma: no cover
    raise ImportError("NHITS needs the optional extra: uv sync --extra nhits") from e

COLUMNS = (TARGET, "relative_humidity_2m", "surface_pressure")
SERIES_ID = "trento"  # neuralforecast handles many series at once; we have one

# Lightning prints several lines per fit; one run per fold and seed would
# bury everything else in the notebook.
for _name in ("pytorch_lightning", "lightning", "lightning.pytorch", "lightning_fabric"):
    logging.getLogger(_name).setLevel(logging.ERROR)


@dataclass(frozen=True)
class NHITSConfig:
    # 168, not the paper's 5 x horizon (120): the same week the MLP sees, so
    # the two models compare on equal information.
    input_size: int = 168
    # False: one mean and spread per column from the training years, as in
    # the paper and our InputSpec. True: each window is scaled by the mean and
    # spread of its own input hours and the forecast scaled back (RevIN, Kim
    # et al. 2022), meant for series whose level drifts, like this one.
    window_scaling: bool = False
    max_steps: int = 1000
    windows_batch_size: int = 256
    learning_rate: float = 1e-3
    val_check_steps: int = 100  # how often the validation loss is logged; it doesn't stop training
    seed: int = 0
    # Hours ahead per forecast. 24 everywhere except the horizon experiment
    # (notebook 11), which tries NHITS at 72, closer to the long horizons it
    # was designed for.
    horizon: int = HORIZON


def to_nf_frame(frame: pd.DataFrame, spec: InputSpec) -> pd.DataFrame:
    """neuralforecast's long format: one row per hour, columns unique_id, ds,
    y and the extra inputs, every column scaled with the spec's training-year
    scalers. Timestamps lose their time zone (the library expects naive ones)
    after we've checked they're consecutive UTC hours."""
    check_hourly_utc(frame.index)
    out = pd.DataFrame({"unique_id": SERIES_ID, "ds": frame.index.tz_localize(None)})
    out["y"] = spec.scalers[TARGET].transform(frame[TARGET].to_numpy())
    for c in spec.columns:
        if c != TARGET:
            out[c] = spec.scalers[c].transform(frame[c].to_numpy())
    if out.drop(columns=["unique_id", "ds"]).isna().to_numpy().any():
        raise ValueError("missing values in the data passed to NHITS")
    return out.reset_index(drop=True)


def build_nhits(config: NHITSConfig, hist_exog: list[str]) -> NHITS:
    return NHITS(
        h=config.horizon,
        input_size=config.input_size,
        # Humidity and pressure are known only up to the origin: past-only
        # inputs. No calendar: in M5 it learned the training years' usual
        # temperature for each date and ran cold on the warm test year.
        hist_exog_list=hist_exog,
        stack_types=["identity"] * 3,
        n_blocks=[1, 1, 1],
        # neuralforecast's default. Despite its docstring ("for each stack"),
        # every block gets the whole list and adds one 512->512 layer per entry,
        # after an input->512 layer with no ReLU before the next. So each block
        # has input->512, then three 512->512 layers with ReLU, then the output
        # layer: deeper than the paper's two layers of 512 (table A3). We kept
        # it because it's what the library and its tutorials run, and the pilot
        # that chose 5,000 steps used it. About 3.2 million weights in total.
        mlp_units=[[512, 512]] * 3,
        n_pool_kernel_size=[2, 2, 1],
        n_freq_downsample=[4, 2, 1],
        pooling_mode="MaxPool1d",
        interpolation_mode="linear",
        loss=MAE(),
        max_steps=config.max_steps,
        learning_rate=config.learning_rate,
        num_lr_decays=3,
        early_stop_patience_steps=-1,
        val_check_steps=config.val_check_steps,
        batch_size=1,  # series per batch; there's only one
        windows_batch_size=config.windows_batch_size,
        scaler_type="standard" if config.window_scaling else "identity",
        random_seed=config.seed,
        accelerator="cpu",
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        enable_checkpointing=False,
    )


class NHITSForecaster:
    """A trained NHITS model plus the scalers its data was prepared with."""

    def __init__(self, nf: NeuralForecast, spec: InputSpec, config: NHITSConfig, data_until: pd.Timestamp):
        self.nf = nf
        self.spec = spec
        self.config = config
        self.data_until = pd.Timestamp(data_until)

    @classmethod
    def fit(cls, frame: pd.DataFrame, val_start: pd.Timestamp, val_end: pd.Timestamp,
            config: NHITSConfig = NHITSConfig(), columns=COLUMNS) -> "NHITSForecaster":
        """Train on every window whose answer ends before `val_start`, and
        log the loss on [val_start, val_end) as training goes. Rows from
        `val_end` on are dropped, so nothing later can reach the model.

        Same rule as time_split: neuralforecast cuts its training windows
        from the data before the last `val_size` hours, so no training answer
        reaches into the validation year."""
        data = frame[frame.index < val_end]
        spec = InputSpec.fit(data[data.index < val_start], columns, calendar=False, input_len=config.input_size)
        val_size = int((data.index >= val_start).sum())
        nf = NeuralForecast(models=[build_nhits(config, [c for c in spec.columns if c != TARGET])], freq="h")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # Lightning's advice about worker counts and the like
            nf.fit(df=to_nf_frame(data, spec), val_size=val_size)
        return cls(nf, spec, config, data_until=data.index[-1])

    @property
    def model(self) -> NHITS:
        return self.nf.models[0]

    def loss_history(self) -> pd.DataFrame:
        """Training and validation MAE by step, in °C. Only meaningful in °C
        with global scaling: with window scaling the library computes the
        training loss inside each window's own scale."""
        std = self.spec.target_scaler.std
        train = pd.DataFrame(self.model.train_trajectories, columns=["step", "train"]).set_index("step")
        val = pd.DataFrame(self.model.valid_trajectories, columns=["step", "val"]).set_index("step")
        return train.join(val, how="outer").astype(float) * std

    def forecast_days(self, frame: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        """One forecast per midnight in [start, end) whose whole answer fits
        before `end`, in °C: rows are origins, columns hours ahead
        1..horizon. Each forecast reads only the input hours before its own
        origin (the library unfolds fixed-length windows; see the tests)."""
        h = self.config.horizon
        data = frame[frame.index < end]
        n_hours = int((data.index >= start).sum())
        if n_hours % HORIZON or data.index[-n_hours].hour != 0:
            raise ValueError("forecast_days needs whole days starting at 00:00 UTC")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cv = self.nf.cross_validation(df=to_nf_frame(data, self.spec), n_windows=None, test_size=n_hours,
                                          step_size=HORIZON, refit=False, use_fitted=True, verbose=False)
        pred = cv["NHITS"].to_numpy().reshape(-1, h)
        origins = pd.DatetimeIndex(cv["ds"].to_numpy()[::h]).tz_localize("UTC")
        return pd.DataFrame(self.spec.target_scaler.inverse(pred), index=origins,
                            columns=range(1, h + 1)).rename_axis("origin")

    def __call__(self, history: pd.DataFrame) -> np.ndarray:
        """The Forecaster contract: 24 temperatures in °C from the hours
        before the origin (`horizon` of them, if set otherwise). Used for the test year, one origin at a time."""
        origin = history.index[-1] + pd.Timedelta(hours=1)
        if origin <= self.data_until:
            raise ValueError(f"model was trained or validated on data up to {self.data_until}, "
                             f"so it can't fairly forecast from {origin}")
        recent = history[list(self.spec.columns)].iloc[-self.config.input_size:]
        if len(recent) < self.config.input_size:
            raise ValueError(f"need {self.config.input_size} hours of history, got {len(recent)}")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = self.nf.predict(df=to_nf_frame(recent, self.spec), verbose=False)
        return self.spec.target_scaler.inverse(out["NHITS"].to_numpy())

