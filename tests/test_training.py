import numpy as np
import pandas as pd
import pytest
import torch

from trento_forecast.checkpoint import load_checkpoint, save_checkpoint
from trento_forecast.networks import LinearNet
from trento_forecast.scaling import Standardizer
from trento_forecast.training import TrainConfig, mae_celsius, predict_scaled, train

# Small sizes keep these tests fast: 8 hours in, 3 out.
IN, OUT = 8, 3


def small_model():
    return LinearNet(input_len=IN, horizon=OUT)


def synthetic(n: int, seed: int):
    """Windows where the answer really is a linear function of the input plus
    a little noise, so a linear model can learn it."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, IN))
    true_W = np.random.default_rng(99).normal(size=(IN, OUT)) / IN
    Y = X @ true_W + 0.05 * rng.normal(size=(n, OUT))
    return X, Y


SCALER = Standardizer(mean=0.0, std=1.0)  # synthetic data is already on the scaled scale


def test_training_learns_and_returns_the_best_epoch():
    X, Y = synthetic(2000, seed=1)
    Xv, Yv = synthetic(300, seed=2)
    untrained = mae_celsius(small_model(), Xv, Yv, SCALER)

    model, history = train(small_model, X, Y, Xv, Yv, SCALER, TrainConfig(lr=1e-2, max_epochs=40, patience=5))

    assert history.val_mae[-1] < untrained / 2
    # The returned weights are the best epoch's, not the last epoch's.
    assert mae_celsius(model, Xv, Yv, SCALER) == pytest.approx(min(history.val_mae), rel=1e-6)
    assert history.val_mae[history.best_epoch - 1] == min(history.val_mae)
    assert len(history.train_loss) == len(history.val_loss) == len(history.val_mae)


def test_early_stopping_gives_up_after_patience():
    # With a learning rate of 0 nothing ever changes, so epoch 1 stays best
    # and training stops once `patience` more epochs fail to beat it.
    X, Y = synthetic(500, seed=1)
    Xv, Yv = synthetic(100, seed=2)
    _, history = train(small_model, X, Y, Xv, Yv, SCALER, TrainConfig(lr=0.0, max_epochs=50, patience=3))
    assert history.best_epoch == 1
    assert len(history.val_mae) == 1 + 3


def test_same_seed_same_model_different_seed_different_model():
    X, Y = synthetic(500, seed=1)
    Xv, Yv = synthetic(100, seed=2)
    cfg = TrainConfig(lr=1e-2, max_epochs=5, patience=5)
    a, _ = train(small_model, X, Y, Xv, Yv, SCALER, cfg)
    b, _ = train(small_model, X, Y, Xv, Yv, SCALER, cfg)
    c, _ = train(small_model, X, Y, Xv, Yv, SCALER, TrainConfig(lr=1e-2, max_epochs=5, patience=5, seed=1))
    assert torch.equal(a.linear.weight, b.linear.weight)
    assert not torch.equal(a.linear.weight, c.linear.weight)


def test_checkpoint_round_trip(tmp_path):
    X, Y = synthetic(500, seed=1)
    Xv, Yv = synthetic(100, seed=2)
    cfg = TrainConfig(lr=1e-2, max_epochs=3, patience=3)
    model, history = train(small_model, X, Y, Xv, Yv, SCALER, cfg)
    scaler = Standardizer(mean=14.21, std=7.84)
    until = pd.Timestamp("2025-10-31 23:00", tz="UTC")

    path = tmp_path / "m.pt"
    save_checkpoint(path, model, scaler, until, cfg, history)
    loaded, loaded_scaler, loaded_until, ckpt = load_checkpoint(path)  # weights_only=True inside

    np.testing.assert_array_equal(predict_scaled(loaded, Xv), predict_scaled(model, Xv))
    assert loaded_scaler == scaler
    assert loaded_until == until
    assert ckpt["model_config"] == {"input_len": IN, "horizon": OUT}
    assert ckpt["best_epoch"] == history.best_epoch
