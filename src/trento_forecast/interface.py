"""The contract every forecaster in this project follows.

Kept in its own module so the evaluator (and later the PyTorch model and
NHITS wrappers) depend on this small contract, not on the baselines.
"""

from typing import Protocol

import numpy as np
import pandas as pd

TARGET = "temperature_2m"
HORIZON = 24  # hours ahead; one forecast covers one UTC day


class Forecaster(Protocol):
    """Anything callable as forecaster(history) -> 24 values.

    history: every row strictly before the forecast origin, with a UTC
        DatetimeIndex at hourly steps and all columns (temperature, humidity,
        pressure). Passing the whole table, not just temperature, means a
        later model can use the extra columns without this contract changing.
        The last row is the hour just before the origin, so the origin is
        history.index[-1] + 1 hour.

    Returns: a float array of shape (HORIZON,). Element 0 is the forecast for
        the origin hour itself (horizon 1), element 23 for origin + 23 hours
        (horizon 24).

    A plain function fits this, and so does a class with __call__ that wraps
    a trained network. Training happens before evaluation, never inside the
    call.
    """

    def __call__(self, history: pd.DataFrame) -> np.ndarray: ...
