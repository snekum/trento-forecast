"""Wrap a trained network so it follows the same Forecaster contract as the
baselines: forecaster(history) -> 24 temperatures in °C. The evaluator then
scores it exactly as it scored them, without knowing what's inside."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from trento_forecast.checkpoint import as_spec, check_sizes_match, load_checkpoint
from trento_forecast.evaluation import check_hourly_utc
from trento_forecast.features import InputSpec
from trento_forecast.scaling import Standardizer


class NeuralForecaster:
    def __init__(self, model: nn.Module, inputs: InputSpec | Standardizer, data_until: pd.Timestamp):
        """inputs: the InputSpec the model was trained with, or a single
        scaler for a temperature-only model from stage 2."""
        self.model = model.eval()
        self.spec = as_spec(inputs)
        check_sizes_match(model, self.spec)
        self.data_until = pd.Timestamp(data_until)
        self.input_len = self.spec.input_len
        self.horizon = model.config["horizon"]

    @classmethod
    def load(cls, path: str | Path) -> "NeuralForecaster":
        model, spec, data_until, _ = load_checkpoint(path)
        return cls(model, spec, data_until)

    def __call__(self, history: pd.DataFrame) -> np.ndarray:
        origin = history.index[-1] + pd.Timedelta(hours=1)
        # Same guard as Climatology: an origin inside the period the model was
        # trained or tuned on would be scored on data it has already seen.
        if origin <= self.data_until:
            raise ValueError(f"model was trained or validated on data up to {self.data_until}, "
                             f"so it can't fairly forecast from {origin}")

        missing = [c for c in self.spec.columns if c not in history.columns]
        if missing:
            raise ValueError(f"history has no {missing} column, which this model reads")
        recent = history[list(self.spec.columns)].iloc[-self.input_len:]
        if len(recent) < self.input_len:
            raise ValueError(f"need {self.input_len} hours of history, got {len(recent)}")
        # The network learned "slot j is 168 - j hours before the origin". A
        # gap would shift every slot by an hour without any error, so check
        # the window is truly 168 consecutive UTC hours, with the evaluator's
        # own check. (spec.inputs checks this too; this one names the origin.)
        check_hourly_utc(recent.index)
        if recent.isna().to_numpy().any():
            raise ValueError(f"missing values in the {self.input_len} hours before {origin}")

        # Exactly what training did, through the same function: scale each
        # column with its saved training scaler, flatten hour by hour, add
        # the calendar for this origin. Only the last week is passed, so the
        # origin sits at position input_len, one past the end.
        x = self.spec.inputs(recent, [self.input_len])
        z = torch.as_tensor(x, dtype=torch.float32)  # already a batch of one: shape (1, n_inputs)
        with torch.no_grad():
            out = self.model(z)[0].numpy()
        # Only temperature comes out, so only its scaling is undone.
        return self.spec.target_scaler.inverse(out)
