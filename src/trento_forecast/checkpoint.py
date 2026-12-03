"""Save a trained model together with everything needed to use it again:
the weights, how to rebuild the network, the input recipe (which columns,
their scalers, whether the calendar is on), and the last hour of data it was
trained or tuned on.

Everything is stored as plain data (strings, numbers, dicts, tensors), so the
file loads with torch.load(weights_only=True). That mode refuses to run
arbitrary code hidden in a file, which an ordinary pickle load would allow.
"""

from dataclasses import asdict
from pathlib import Path

import pandas as pd
import torch
from torch import nn

from trento_forecast.features import InputSpec
from trento_forecast.networks import MODELS
from trento_forecast.scaling import Standardizer
from trento_forecast.training import History, TrainConfig


def as_spec(inputs: InputSpec | Standardizer) -> InputSpec:
    """Stage 2 code passes a single temperature scaler; that's input set A."""
    return InputSpec.temperature_only(inputs) if isinstance(inputs, Standardizer) else inputs


def check_sizes_match(model: nn.Module, spec: InputSpec) -> None:
    """The network's first layer must take exactly as many numbers as the
    recipe produces. PyTorch would catch a mismatch at the first forecast,
    but saving a model with the wrong recipe is a mistake worth stopping at
    the moment it's made, with a message that says what went wrong."""
    if model.config["n_inputs"] != spec.n_inputs:
        raise ValueError(f"the network takes {model.config['n_inputs']} inputs, "
                         f"but the input recipe {list(spec.columns)} (calendar {spec.calendar}) "
                         f"makes {spec.n_inputs}")


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    inputs: InputSpec | Standardizer,
    data_until: pd.Timestamp,
    config: TrainConfig,
    history: History,
) -> None:
    """inputs: the InputSpec the model was trained with, or a single scaler
    for a temperature-only model from stage 2.

    data_until: the last hour whose value the model was trained or
    validated on. A forecast from an origin at or before it would be scored
    on data the model was tuned with, so the forecaster refuses those."""
    spec = as_spec(inputs)
    check_sizes_match(model, spec)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_name": type(model).__name__,
        "model_config": model.config,
        "state_dict": model.state_dict(),
        "inputs": spec.to_dict(),
        "data_until": pd.Timestamp(data_until).isoformat(),
        "train_config": asdict(config),
        # Plain int and float: a numpy number here would make the file refuse
        # to load with weights_only=True, which only accepts plain data.
        "best_epoch": int(history.best_epoch),
        "best_val_mae": float(min(history.val_mae)),
    }, path)


def load_checkpoint(path: str | Path) -> tuple[nn.Module, InputSpec, pd.Timestamp, dict]:
    """Returns the model (in eval mode), its input recipe, data_until, and
    the raw checkpoint dict for anything else worth reporting.

    Also reads stage 2 checkpoints (models/linear.pt, models/mlp.pt). Those
    stored the network size as "input_len" and a single temperature scaler
    instead of a recipe; both mean input set A, so they load as that.
    """
    ckpt = torch.load(path, weights_only=True)
    model_config = dict(ckpt["model_config"])
    if "input_len" in model_config:  # stage 2 format
        model_config["n_inputs"] = model_config.pop("input_len")
    if "inputs" in ckpt:
        spec = InputSpec.from_dict(ckpt["inputs"])
    else:  # stage 2 format
        spec = InputSpec.temperature_only(Standardizer.from_dict(ckpt["scaler"]))

    model = MODELS[ckpt["model_name"]](**model_config)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    check_sizes_match(model, spec)
    return model, spec, pd.Timestamp(ckpt["data_until"]), ckpt
