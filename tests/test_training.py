import numpy as np
import pandas as pd
import pytest
import torch

from trento_forecast.checkpoint import load_checkpoint, save_checkpoint
from trento_forecast.features import InputSpec
from trento_forecast.networks import MLP
from trento_forecast.networks import LinearNet
from trento_forecast.scaling import Standardizer
from trento_forecast.training import History, TrainConfig, mae_celsius, predict_scaled, train

# Small sizes keep these tests fast: 8 hours in, 3 out.
IN, OUT = 8, 3


def small_model():
    return LinearNet(n_inputs=IN, horizon=OUT)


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
    save_checkpoint(path, model, InputSpec.temperature_only(scaler, input_len=IN), until, cfg, history)
    loaded, loaded_spec, loaded_until, ckpt = load_checkpoint(path)  # weights_only=True inside

    np.testing.assert_array_equal(predict_scaled(loaded, Xv), predict_scaled(model, Xv))
    assert loaded_spec == InputSpec.temperature_only(scaler, input_len=IN)
    assert loaded_until == until
    assert ckpt["model_config"] == {"n_inputs": IN, "horizon": OUT}
    assert ckpt["best_epoch"] == history.best_epoch


# --- checkpoints with an input recipe ----------------------------------------

COLS = ("temperature_2m", "relative_humidity_2m", "surface_pressure")
UNTIL = pd.Timestamp("2025-10-31 23:00", tz="UTC")
ONE_EPOCH = History(val_mae=[1.0], best_epoch=1)


def three_column_spec(input_len: int = IN) -> InputSpec:
    scalers = {COLS[0]: Standardizer(14.21, 7.84), COLS[1]: Standardizer(73.42, 15.73),
               COLS[2]: Standardizer(993.93, 7.38)}
    return InputSpec(columns=COLS, scalers=scalers, calendar=True, input_len=input_len)


def test_checkpoint_keeps_the_whole_input_recipe(tmp_path):
    spec = three_column_spec()
    torch.manual_seed(0)
    model = MLP(n_inputs=spec.n_inputs, hidden=16, n_hidden=2, horizon=OUT)  # 8 hours x 3 + 4 = 28 inputs
    save_checkpoint(tmp_path / "m.pt", model, spec, UNTIL, TrainConfig(), ONE_EPOCH)
    loaded, loaded_spec, _, ckpt = load_checkpoint(tmp_path / "m.pt")

    # Columns in the same order, the same three scalers, calendar still on:
    # without all of these a forecast can't rebuild the input it trained on.
    assert loaded_spec == spec
    assert ckpt["model_config"]["n_inputs"] == 28
    X = np.random.default_rng(0).normal(size=(5, 28))
    np.testing.assert_array_equal(predict_scaled(loaded, X), predict_scaled(model, X))


def test_save_refuses_a_recipe_that_does_not_fit_the_network(tmp_path):
    spec = three_column_spec()
    with pytest.raises(ValueError, match="takes 8 inputs"):
        save_checkpoint(tmp_path / "m.pt", LinearNet(n_inputs=IN, horizon=OUT), spec, UNTIL,
                        TrainConfig(), ONE_EPOCH)


def test_stage_2_checkpoints_still_load_as_temperature_only(tmp_path):
    # Written in the exact layout stage 2 used for models/linear.pt and mlp.pt:
    # the size under "input_len" and a bare scaler, no input recipe.
    model = LinearNet(n_inputs=168, horizon=24)
    torch.save({
        "model_name": "LinearNet",
        "model_config": {"input_len": 168, "horizon": 24},
        "state_dict": model.state_dict(),
        "scaler": {"mean": 14.21, "std": 7.84},
        "data_until": UNTIL.isoformat(),
        "train_config": {}, "best_epoch": 1, "best_val_mae": 1.0,
    }, tmp_path / "old.pt")
    loaded, spec, until, _ = load_checkpoint(tmp_path / "old.pt")

    assert spec == InputSpec.temperature_only(Standardizer(14.21, 7.84))
    assert spec.n_inputs == 168 and until == UNTIL
    X = np.random.default_rng(0).normal(size=(3, 168))
    np.testing.assert_array_equal(predict_scaled(loaded, X), predict_scaled(model, X))


def test_checkpoint_with_numpy_numbers_still_loads_safely(tmp_path):
    # A score computed with numpy (np.float64) must not end up in the file as
    # a numpy object: weights_only=True refuses anything but plain data.
    model = LinearNet(n_inputs=IN, horizon=OUT)
    history = History(val_mae=[np.float64(1.163)], best_epoch=np.int64(0))
    save_checkpoint(tmp_path / "m.pt", model, InputSpec.temperature_only(SCALER, input_len=IN), UNTIL,
                    TrainConfig(), history)
    _, _, _, ckpt = load_checkpoint(tmp_path / "m.pt")
    assert type(ckpt["best_val_mae"]) is float and ckpt["best_val_mae"] == 1.163
