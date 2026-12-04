"""The networks themselves. Each takes a batch of scaled, flattened inputs,
shape (batch, n_inputs), and returns scaled forecasts, shape (batch, horizon).
n_inputs is 168 for temperature alone, or 508 with humidity, pressure and the
calendar (see InputSpec in features.py); the networks don't need to know
which numbers are which, only how many there are.
Scaling, windowing and training live elsewhere, so these stay small enough to
read at a glance.
"""

import torch
from torch import nn

from trento_forecast.interface import HORIZON
# The default size is temperature alone (168 inputs), so stage 2 code that
# builds LinearNet() or MLP(hidden=64) without a size keeps working.
from trento_forecast.windows import INPUT_LEN


class LinearNet(nn.Module):
    """Each of the 24 forecast hours is its own weighted sum of the inputs,
    plus a constant: y = W x + b, with W of shape (24, n_inputs). With
    temperature alone that's (24, 168), one weight per past hour.

    This is linear regression with 24 outputs, fitted by gradient descent.
    Persistence, seasonal naive and shifted seasonal naive are all special
    cases (particular choices of W and b), so with the right weights it can
    do anything they do. Training finds the weights that fit the training
    years best.
    """

    def __init__(self, n_inputs: int = INPUT_LEN, horizon: int = HORIZON):
        super().__init__()
        # Kept so a checkpoint can rebuild the same shape before loading weights.
        self.config = {"n_inputs": n_inputs, "horizon": horizon}
        self.linear = nn.Linear(n_inputs, horizon)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


class MLP(nn.Module):
    """Linear layers with a ReLU bend between them:

        n_inputs -> hidden -> ReLU -> ... (n_hidden times) ... -> horizon

    Each hidden unit is a weighted sum of the layer before: a feature that
    training invents. ReLU, max(0, x), lets a feature be "off" in some
    situations and "on" in others. Without it the stacked layers would
    multiply out into a single weight table, the linear model again; with
    it, the network can follow different linear rules in different kinds of
    weather.

    ReLU rather than sigmoid or tanh because those flatten out for large
    inputs and then pass almost no gradient back, so learning stalls. Width
    and depth are hyperparameters, chosen on the validation year.

    dropout (Srivastava et al., JMLR 2014): while training, each hidden
    unit's output is set to zero at random with this probability, and the
    survivors are scaled up so the average stays the same. A network that
    can't count on any one unit being there has a harder time memorising
    single training windows. It's switched off when predicting (model.eval()).
    """

    def __init__(self, n_inputs: int = INPUT_LEN, hidden: int = 256, n_hidden: int = 2,
                 horizon: int = HORIZON, dropout: float = 0.0):
        super().__init__()
        if n_hidden < 1:
            raise ValueError("an MLP needs at least one hidden layer; use LinearNet for none")
        if not 0.0 <= dropout < 1.0:
            raise ValueError(f"dropout is a probability below 1, got {dropout}")
        self.config = {"n_inputs": n_inputs, "hidden": hidden, "n_hidden": n_hidden, "horizon": horizon,
                       "dropout": dropout}
        layers: list[nn.Module] = []
        width_in = n_inputs
        for _ in range(n_hidden):
            layers += [nn.Linear(width_in, hidden), nn.ReLU()]
            # Added only when asked for, so an MLP without dropout has exactly
            # the layers it had before: same weight names in old checkpoints,
            # and the same random numbers drawn, so earlier runs reproduce.
            # After the ReLU, on the hidden unit's output, as in the paper.
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            width_in = hidden
        layers.append(nn.Linear(width_in, horizon))  # no ReLU on the output: temperatures can be negative
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class LinearPlusMLP(nn.Module):
    """forecast = linear part + MLP part, added together.

    The plain MLP lost to the linear model for the first few hours: copying
    the latest reading is one straight line for the linear model, but the MLP
    has to rebuild it from bent pieces. Here a straight path (a skip
    connection) does the copying, and the MLP only has to learn corrections
    on top, such as the afternoon where the linear model is weakest. With the
    MLP's output at zero, this is exactly the linear model.
    """

    def __init__(self, n_inputs: int = INPUT_LEN, hidden: int = 256, n_hidden: int = 2,
                 horizon: int = HORIZON):
        super().__init__()
        self.config = {"n_inputs": n_inputs, "hidden": hidden, "n_hidden": n_hidden, "horizon": horizon}
        self.linear = nn.Linear(n_inputs, horizon)
        self.mlp = MLP(n_inputs, hidden, n_hidden, horizon)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x) + self.mlp(x)


# Name -> class, so a checkpoint can store a plain string and loading can
# rebuild the right network. torch.load(weights_only=True) won't unpickle a
# class, only plain data, so the name is what gets saved.
MODELS: dict[str, type[nn.Module]] = {"LinearNet": LinearNet, "MLP": MLP, "LinearPlusMLP": LinearPlusMLP}
