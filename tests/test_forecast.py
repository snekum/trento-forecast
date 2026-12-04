import io

import numpy as np
import pandas as pd
import pytest
import torch

from trento_forecast.checkpoint import save_checkpoint
from trento_forecast.features import InputSpec
from trento_forecast.forecast import forecast, load_weather, main
from trento_forecast.networks import MLP
from trento_forecast.neural_forecaster import AveragedForecaster, NeuralForecaster
from trento_forecast.training import History, TrainConfig

COLS = ("temperature_2m", "relative_humidity_2m", "surface_pressure")
UNTIL = pd.Timestamp("2024-01-20 23:00", tz="UTC")


def weather(days: int = 30) -> pd.DataFrame:
    index = pd.date_range("2024-01-01", periods=days * 24, freq="h", tz="UTC", name="time")
    rng = np.random.default_rng(0)
    hours = np.arange(len(index))
    return pd.DataFrame({
        "temperature_2m": 10 + 5 * np.sin(2 * np.pi * (hours - 9) / 24) + rng.normal(0, 0.5, len(index)),
        "relative_humidity_2m": 75 + rng.normal(0, 3, len(index)),
        "surface_pressure": 994 + np.cumsum(rng.normal(0, 0.3, len(index))),
    }, index=index)


def model(df: pd.DataFrame, seed: int = 0, until: pd.Timestamp = UNTIL) -> NeuralForecaster:
    spec = InputSpec.fit(df.loc[:until], COLS, calendar=True)
    torch.manual_seed(seed)  # untrained weights are enough to test the plumbing
    return NeuralForecaster(MLP(n_inputs=spec.n_inputs, hidden=8, n_hidden=2), spec, until)


def test_default_is_the_day_after_the_data_ends():
    df = weather()
    out = forecast(model(df), df)
    assert out.index[0] == df.index[-1] + pd.Timedelta(hours=1)
    assert len(out) == 24 and out.index.freq == "h" and str(out.index.tz) == "UTC"


def test_same_numbers_as_calling_the_model_on_the_rows_before_the_origin():
    df = weather()
    m = model(df)
    origin = pd.Timestamp("2024-01-25", tz="UTC")
    out = forecast(m, df, "2024-01-25")  # a plain date means 00:00 UTC
    np.testing.assert_array_equal(out.to_numpy(), m(df[df.index < origin]))
    assert out.index[0] == origin


def test_rows_after_the_origin_change_nothing():
    # Later rows in the file must not reach the forecast.
    df = weather()
    m = model(df)
    changed = df.copy()
    changed.loc["2024-01-25":, "temperature_2m"] = 99.0
    np.testing.assert_array_equal(forecast(m, df, "2024-01-25"), forecast(m, changed, "2024-01-25"))


@pytest.mark.parametrize("origin, message", [
    ("2024-01-25 06:00", "00:00 UTC"),  # not a midnight
    ("2024-02-05", "latest possible start"),  # the data ends on 30 January
    ("2024-01-15", "trained or validated"),  # inside the model's own data
])
def test_refuses_bad_origins(origin, message):
    df = weather()
    with pytest.raises(ValueError, match=message):
        forecast(model(df), df, origin)


def test_command_line_prints_24_rows_of_csv(tmp_path, capsys):
    df = weather()
    m = model(df)
    save_checkpoint(tmp_path / "m.pt", m.model, m.spec, UNTIL, TrainConfig(), History(val_mae=[1.0], best_epoch=1))
    df.to_csv(tmp_path / "weather.csv")
    pd.testing.assert_frame_equal(load_weather(tmp_path / "weather.csv"), df, check_freq=False)

    assert main(["--model", str(tmp_path / "m.pt"), "--data", str(tmp_path / "weather.csv"), "--origin", "2024-01-25"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "time,temperature_2m" and len(lines) == 25
    assert lines[1].startswith("2024-01-25 00:00:00+00:00,")

    assert main(["--model", str(tmp_path / "m.pt"), "--data", str(tmp_path / "weather.csv"), "--origin", "2024-01-25 06:00"]) == 2
    assert "error: forecasts start at 00:00 UTC" in capsys.readouterr().err


def test_average_is_the_hour_by_hour_mean_of_its_models():
    df = weather()
    a, b = model(df, seed=0), model(df, seed=1)
    history = df[df.index < pd.Timestamp("2024-01-25", tz="UTC")]
    assert not np.allclose(a(history), b(history))  # two different models, or the test proves nothing
    np.testing.assert_allclose(AveragedForecaster([a, b])(history), (a(history) + b(history)) / 2)


def test_average_refuses_a_start_inside_any_models_data():
    # One model was tuned up to 22 January: the average can't be scored on
    # 21 January, even though the other model never saw it.
    df = weather()
    later = model(df, seed=1, until=pd.Timestamp("2024-01-22 23:00", tz="UTC"))
    avg = AveragedForecaster([model(df), later])
    assert avg.data_until == later.data_until
    with pytest.raises(ValueError, match="trained or validated"):
        forecast(avg, df, "2024-01-22")


def test_command_line_averages_several_checkpoints(tmp_path, capsys):
    df = weather()
    df.to_csv(tmp_path / "weather.csv")
    paths = []
    for seed in (0, 1):
        m = model(df, seed=seed)
        paths.append(str(tmp_path / f"m{seed}.pt"))
        save_checkpoint(paths[-1], m.model, m.spec, UNTIL, TrainConfig(), History(val_mae=[1.0], best_epoch=1))

    assert main(["--model", *paths, "--data", str(tmp_path / "weather.csv"), "--origin", "2024-01-25"]) == 0
    out = capsys.readouterr()
    printed = pd.read_csv(io.StringIO(out.out))["temperature_2m"].to_numpy()
    expected = forecast(AveragedForecaster.load(paths), df, "2024-01-25").round(2).to_numpy()
    np.testing.assert_array_equal(printed, expected)
    assert out.err.startswith("average of m0.pt (MLP), m1.pt (MLP)")


def test_default_model_is_the_final_pick():
    from trento_forecast.forecast import DEFAULT_MODELS
    assert [p.name for p in DEFAULT_MODELS] == ["mlp64_seed0.pt", "mlp64_seed1.pt"]
