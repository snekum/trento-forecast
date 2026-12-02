"""Rescale temperatures to around 0 with a spread of about 1 before they go
into a network, and back to °C afterwards.

Networks train more easily on numbers of that size: with raw values of 15 to
30, the first weighted sums come out large, and the optimiser spends its
early steps just shrinking them.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Standardizer:
    """z = (x - mean) / std, with mean and std taken from the training rows.

    One mean and one std for the whole series, not one per input position:
    the same temperature then maps to the same number whether it's in the
    input or the answer, so the model's job doesn't change shape because of
    the scaling. Frozen, so a fitted scaler can't be changed by accident
    after the model was trained with it.
    """

    mean: float
    std: float

    @classmethod
    def fit(cls, train_values) -> "Standardizer":
        """Learn mean and std from the training rows only.

        Pass the training period, never data that includes validation or the
        test year. The test year was about 1 °C warmer than the training
        years; a mean that included it would quietly tell the model the
        future runs warm.
        """
        values = np.asarray(train_values, dtype=float)
        if values.size == 0 or np.isnan(values).any():
            raise ValueError("can't fit on empty data or data with NaN")
        std = values.std()
        if not std > 0:
            raise ValueError("training values have no spread, so they can't be scaled")
        # Plain floats, not numpy scalars, so the scaler can go in a
        # checkpoint that loads with torch.load(weights_only=True).
        return cls(mean=float(values.mean()), std=float(std))

    def transform(self, x) -> np.ndarray:
        return (np.asarray(x, dtype=float) - self.mean) / self.std

    def inverse(self, z) -> np.ndarray:
        return np.asarray(z, dtype=float) * self.std + self.mean

    def to_dict(self) -> dict[str, float]:
        return {"mean": self.mean, "std": self.std}

    @classmethod
    def from_dict(cls, d: dict) -> "Standardizer":
        return cls(mean=float(d["mean"]), std=float(d["std"]))
