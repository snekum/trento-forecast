import numpy as np
import pytest

from trento_forecast.scaling import Standardizer


def test_training_values_come_out_with_mean_0_and_std_1():
    rng = np.random.default_rng(0)
    train = rng.normal(14.0, 7.0, size=5000)
    scaler = Standardizer.fit(train)

    z = scaler.transform(train)
    assert z.mean() == pytest.approx(0.0, abs=1e-12)
    assert z.std() == pytest.approx(1.0)


def test_inverse_undoes_transform():
    scaler = Standardizer(mean=14.25, std=7.5)
    x = np.array([[-11.8, 0.0, 14.25, 38.1]])
    np.testing.assert_allclose(scaler.inverse(scaler.transform(x)), x)
    # Shapes pass straight through, so a whole batch of windows can be scaled at once.
    assert scaler.transform(x).shape == x.shape


def test_fit_sees_only_what_it_is_given():
    # A series that warms over time, like ours. Fitting on the early part
    # must give the early part's mean, not the mean of everything.
    series = np.linspace(10.0, 20.0, 1000)
    train, later = series[:800], series[800:]
    scaler = Standardizer.fit(train)

    assert scaler.mean == pytest.approx(train.mean())
    assert scaler.mean < series.mean()
    # The later, warmer data comes out above 0 in scaled units. The model has
    # to cope with that from the input, not from the scaling.
    assert scaler.transform(later).mean() > 0


def test_refuses_flat_or_missing_data():
    with pytest.raises(ValueError, match="spread"):
        Standardizer.fit(np.full(100, 5.0))
    with pytest.raises(ValueError, match="NaN"):
        Standardizer.fit(np.array([1.0, np.nan, 3.0]))


def test_round_trips_through_a_plain_dict():
    scaler = Standardizer.fit(np.array([10.0, 12.0, 17.0]))
    d = scaler.to_dict()
    # Plain Python floats, so torch.load(weights_only=True) can read them back.
    assert all(type(v) is float for v in d.values())
    assert Standardizer.from_dict(d) == scaler
