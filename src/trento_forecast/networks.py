"""The networks themselves. Each takes a batch of scaled input windows,
shape (batch, input_len), and returns scaled forecasts, shape (batch, horizon).
Scaling, windowing and training live elsewhere, so these stay small enough to
read at a glance.
"""

import torch
from torch import nn

from trento_forecast.interface import HORIZON
from trento_forecast.windows import INPUT_LEN


class LinearNet(nn.Module):
    """Each of the 24 forecast hours is its own weighted sum of the 168 input
    hours, plus a constant: y = W x + b, with W of shape (24, 168).

    This is linear regression with 24 outputs, fitted by gradient descent.
    Persistence, seasonal naive and shifted seasonal naive are all special
    cases (particular choices of W and b), so with the right weights it can
    do anything they do. Training finds the weights that fit the training
    years best.
    """

    def __init__(self, input_len: int = INPUT_LEN, horizon: int = HORIZON):
        super().__init__()
        # Kept so a checkpoint can rebuild the same shape before loading weights.
        self.config = {"input_len": input_len, "horizon": horizon}
        self.linear = nn.Linear(input_len, horizon)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


# Name -> class, so a checkpoint can store a plain string and loading can
# rebuild the right network. torch.load(weights_only=True) won't unpickle a
# class, only plain data, so the name is what gets saved.
MODELS: dict[str, type[nn.Module]] = {"LinearNet": LinearNet}
