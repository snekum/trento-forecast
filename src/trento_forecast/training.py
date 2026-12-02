"""Train a network on scaled windows, stopping when the validation score stops
improving.

The caller does the data preparation (split, fit the scaler on training rows,
scale, cut windows) so each of those steps stays visible in the notebook.
This module only runs the optimisation.
"""

import copy
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from trento_forecast.scaling import Standardizer


@dataclass(frozen=True)
class TrainConfig:
    lr: float = 1e-3  # Adam's usual default; how far each update moves the weights
    batch_size: int = 256  # see the batch-size measurements in the study notes
    max_epochs: int = 200  # a ceiling only; early stopping normally ends training long before
    patience: int = 10  # epochs without a new best validation score before giving up
    seed: int = 0  # fixes both the starting weights and the shuffling order


@dataclass
class History:
    train_loss: list[float] = field(default_factory=list)  # mean squared error, scaled units
    val_loss: list[float] = field(default_factory=list)  # same units, so the two curves compare directly
    val_mae: list[float] = field(default_factory=list)  # °C, the number early stopping watches
    best_epoch: int = 0  # 1-based; the weights returned are from this epoch


def _tensor(a: np.ndarray) -> torch.Tensor:
    # float32 is what PyTorch layers use by default, and half the memory of float64.
    return torch.as_tensor(np.asarray(a), dtype=torch.float32)


def predict_scaled(model: nn.Module, X: np.ndarray) -> np.ndarray:
    """Run the model without training it: eval() switches off training-only
    behaviour such as dropout (none in the linear model, but the MLP may
    have it), and no_grad() skips the bookkeeping needed for backprop."""
    model.eval()
    with torch.no_grad():
        return model(_tensor(X)).numpy().astype(float)


def mae_celsius(model: nn.Module, X: np.ndarray, Y: np.ndarray, scaler: Standardizer) -> float:
    """Mean absolute error in °C, after undoing the scaling on both sides."""
    pred = scaler.inverse(predict_scaled(model, X))
    return float(np.abs(pred - scaler.inverse(Y)).mean())


def train(
    make_model: Callable[[], nn.Module],
    X_train: np.ndarray,
    Y_train: np.ndarray,
    X_val: np.ndarray,
    Y_val: np.ndarray,
    scaler: Standardizer,
    config: TrainConfig = TrainConfig(),
) -> tuple[nn.Module, History]:
    """Fit a fresh model with Adam on mean squared error, checking the
    validation year after every epoch.

    All X and Y are already scaled. The model is built here, after seeding,
    so the same seed always gives the same starting weights and the same
    batches, and so the same result on the same machine.

    Early stopping: keep a copy of the weights from the epoch with the lowest
    validation MAE so far. Once `patience` epochs pass without beating it,
    stop and return that copy, not the last weights. Training loss keeps
    falling for as long as you let it; validation tells us when further
    fitting stops helping on data the model hasn't trained on.
    """
    torch.manual_seed(config.seed)
    model = make_model()
    optimiser = torch.optim.Adam(model.parameters(), lr=config.lr)
    loss_fn = nn.MSELoss()

    # shuffle=True draws a new random order every epoch. Safe for windows:
    # each row carries its own past, so mixing rows from different years in
    # one batch leaks nothing. Its own generator keeps the order reproducible.
    loader = DataLoader(
        TensorDataset(_tensor(X_train), _tensor(Y_train)),
        batch_size=config.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(config.seed),
    )

    history = History()
    best_mae, best_state, epochs_since_best = float("inf"), None, 0

    for epoch in range(1, config.max_epochs + 1):
        model.train()
        total, count = 0.0, 0
        for xb, yb in loader:
            loss = loss_fn(model(xb), yb)
            optimiser.zero_grad()  # gradients add up across calls unless cleared
            loss.backward()  # work out how each weight should change to lower this batch's loss
            optimiser.step()  # move every weight a little in that direction: one update per batch
            total += loss.item() * len(xb)
            count += len(xb)
        # Averaged over the epoch while the weights were still changing, so it
        # lags slightly behind the end-of-epoch model. Standard practice, and
        # fine for watching the trend.
        history.train_loss.append(total / count)

        pred_val = predict_scaled(model, X_val)
        history.val_loss.append(float(((pred_val - Y_val) ** 2).mean()))
        val_mae = mae_celsius(model, X_val, Y_val, scaler)
        history.val_mae.append(val_mae)

        if val_mae < best_mae:
            # deepcopy, because state_dict() returns the live tensors that the
            # next update would overwrite.
            best_mae, best_state, epochs_since_best = val_mae, copy.deepcopy(model.state_dict()), 0
            history.best_epoch = epoch
        else:
            epochs_since_best += 1
            if epochs_since_best >= config.patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    return model, history
