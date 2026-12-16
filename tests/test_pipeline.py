"""Basic tests for the AvoCast pipeline (run with: pytest)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from avocast import evaluate, forecast, load_data, prepare_series, price_signal  # noqa: E402


@pytest.fixture(scope="module")
def series():
    return prepare_series(load_data())


def test_data_is_clean():
    df = load_data()
    assert len(df) == 18249
    assert df.isna().sum().sum() == 0
    assert (df["Date"].dt.dayofweek == 6).all()          # all dates are Sundays


def test_series_is_weekly_and_complete(series):
    assert list(series.columns) == ["ds", "y"]
    assert len(series) == 169
    assert series["y"].notna().all()
    assert (series["ds"].diff().dropna().dt.days == 7).all()


def test_unknown_region_raises():
    with pytest.raises(ValueError):
        prepare_series(load_data(), region="Atlantis")


def test_evaluate():
    m = evaluate([1.0, 2.0], [1.1, 1.8])
    assert m["MAE"] == pytest.approx(0.15)
    assert m["MAPE"] == pytest.approx(10.0)


def test_forecast_and_signal(series):
    fc, _ = forecast(series, weeks=13)
    assert len(fc) == len(series) + 13
    assert np.isfinite(fc["yhat"]).all()
    sig = price_signal(fc, series["ds"].max())
    assert sig["signal"] in {"RISING", "FALLING", "STABLE"}
    assert len(sig["actions"]) == 3


def test_model_beats_seasonal_naive(series):
    """Quality gate: the tuned model must beat 'same week last year' on the test period."""
    n_train = int(round(len(series) * 0.8))
    train, test = series.iloc[:n_train], series.iloc[n_train:]
    fc, _ = forecast(train, weeks=len(test))
    model_mape = evaluate(test["y"], fc["yhat"].iloc[n_train:])["MAPE"]
    naive_mape = evaluate(test["y"], series["y"].shift(52).iloc[n_train:])["MAPE"]
    assert model_mape < naive_mape
