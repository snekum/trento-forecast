"""Save a trained model together with everything needed to use it again:
the weights, how to rebuild the network, the scaler, and the last hour of
data it was trained or tuned on.

Everything is stored as plain data (strings, numbers, dicts, tensors), so the
file loads with torch.load(weights_only=True). That mode refuses to run
arbitrary code hidden in a file, which an ordinary pickle load would allow.
"""

from dataclasses import asdict
from pathlib import Path

import pandas as pd
import torch
from torch import nn

from trento_forecast.networks import MODELS
from trento_forecast.scaling import Standardizer
from trento_forecast.training import History, TrainConfig


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    scaler: Standardizer,
    data_until: pd.Timestamp,
    config: TrainConfig,
    history: History,
) -> None:
    """data_until: the last hour whose value the model was trained or
    validated on. A forecast from an origin at or before it would be scored
    on data the model was tuned with, so the forecaster refuses those."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_name": type(model).__name__,
        "model_config": model.config,
        "state_dict": model.state_dict(),
        "scaler": scaler.to_dict(),
        "data_until": pd.Timestamp(data_until).isoformat(),
        "train_config": asdict(config),
        "best_epoch": history.best_epoch,
        "best_val_mae": min(history.val_mae),
    }, path)


def load_checkpoint(path: str | Path) -> tuple[nn.Module, Standardizer, pd.Timestamp, dict]:
    """Returns the model (in eval mode), its scaler, data_until, and the raw
    checkpoint dict for anything else worth reporting."""
    ckpt = torch.load(path, weights_only=True)
    model = MODELS[ckpt["model_name"]](**ckpt["model_config"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, Standardizer.from_dict(ckpt["scaler"]), pd.Timestamp(ckpt["data_until"]), ckpt
