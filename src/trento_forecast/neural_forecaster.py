"""Wrap a trained network so it follows the same Forecaster contract as the
baselines: forecaster(history) -> 24 temperatures in °C. The evaluator then
scores it exactly as it scored them, without knowing what's inside."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from trento_forecast.checkpoint import load_checkpoint
from trento_forecast.evaluation import check_hourly_utc
from trento_forecast.interface import TARGET
from trento_forecast.scaling import Standardizer


class NeuralForecaster:
    def __init__(self, model: nn.Module, scaler: Standardizer, data_until: pd.Timestamp):
        self.model = model.eval()
        self.scaler = scaler
        self.data_until = pd.Timestamp(data_until)
        self.input_len = model.config["input_len"]
        self.horizon = model.config["horizon"]

    @classmethod
    def load(cls, path: str | Path) -> "NeuralForecaster":
        model, scaler, data_until, _ = load_checkpoint(path)
        return cls(model, scaler, data_until)

    def __call__(self, history: pd.DataFrame) -> np.ndarray:
        origin = history.index[-1] + pd.Timedelta(hours=1)
        # Same guard as Climatology: an origin inside the period the model was
        # trained or tuned on would be scored on data it has already seen.
        if origin <= self.data_until:
            raise ValueError(f"model was trained or validated on data up to {self.data_until}, "
                             f"so it can't fairly forecast from {origin}")

        recent = history[TARGET].iloc[-self.input_len:]
        if len(recent) < self.input_len:
            raise ValueError(f"need {self.input_len} hours of history, got {len(recent)}")
        # The network learned "column 167 is the hour just before the origin,
        # column 144 is 24 hours before that". A gap would shift every column
        # by an hour without any error, so check the window is truly 168
        # consecutive UTC hours, with the evaluator's own check.
        check_hourly_utc(recent.index)
        x = recent.to_numpy(dtype=float)
        if np.isnan(x).any():
            raise ValueError(f"missing values in the {self.input_len} hours before {origin}")

        # Exactly what training did: scale with the saved training mean and
        # std, run the network, undo the scaling.
        z = torch.as_tensor(self.scaler.transform(x), dtype=torch.float32)[None, :]  # a batch of one
        with torch.no_grad():
            out = self.model(z)[0].numpy()
        return self.scaler.inverse(out)
