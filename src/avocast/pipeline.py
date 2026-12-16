"""AvoCast pipeline: data preparation, Prophet model, forecast and business signal.

The same functions are used by the notebook results, the Streamlit app, the weekly
retraining script and the tests, so all parts of the project work with identical logic.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from prophet import Prophet

for _name in ("cmdstanpy", "prophet", "prophet.models", "prophet.forecaster"):
    logging.getLogger(_name).disabled = True

DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "avocado.csv"

# Settings chosen with cross-validation in the notebook (Section 10)
BEST_CPS = 0.01   # changepoint_prior_scale: smooth trend
BEST_SPS = 1.0    # seasonality_prior_scale

HOLIDAYS = pd.concat([
    pd.DataFrame({"holiday": "thanksgiving",
                  "ds": pd.to_datetime(["2015-11-26", "2016-11-24", "2017-11-23", "2018-11-22"]),
                  "lower_window": 0, "upper_window": 3}),   # Thursday -> Sunday of the same week
    pd.DataFrame({"holiday": "super_bowl",
                  "ds": pd.to_datetime(["2015-02-01", "2016-02-07", "2017-02-05", "2018-02-04"]),
                  "lower_window": 0, "upper_window": 0}),
])


def load_data(path: str | Path = DATA_PATH) -> pd.DataFrame:
    """Load the Kaggle avocado dataset and parse the dates."""
    df = pd.read_csv(path)
    df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")])
    df["Date"] = pd.to_datetime(df["Date"])
    return df


def prepare_series(df: pd.DataFrame, region: str = "TotalUS", avocado_type: str = "conventional") -> pd.DataFrame:
    """Filter one region/type and return a gap-free weekly series with columns ds and y."""
    ts = (df.loc[(df["region"] == region) & (df["type"] == avocado_type), ["Date", "AveragePrice"]]
            .rename(columns={"Date": "ds", "AveragePrice": "y"})
            .sort_values("ds")
            .set_index("ds"))
    if ts.empty:
        raise ValueError(f"No data for region={region!r}, type={avocado_type!r}")
    ts = ts.resample("W-SUN").mean()
    ts["y"] = ts["y"].interpolate()
    return ts.reset_index()


def make_model(cps: float = BEST_CPS, sps: float = BEST_SPS) -> Prophet:
    """Prophet with yearly + weekly seasonality and Thanksgiving / Super Bowl holidays."""
    return Prophet(yearly_seasonality=True, weekly_seasonality=True, daily_seasonality=False,
                   holidays=HOLIDAYS, changepoint_prior_scale=cps, seasonality_prior_scale=sps)


def evaluate(actual, predicted) -> dict:
    """MAE in USD and MAPE in percent."""
    actual, predicted = np.asarray(actual, dtype=float), np.asarray(predicted, dtype=float)
    return {"MAE": float(np.mean(np.abs(actual - predicted))),
            "MAPE": float(np.mean(np.abs((actual - predicted) / actual)) * 100)}


def forecast(series: pd.DataFrame, weeks: int = 13, **model_kwargs) -> tuple[pd.DataFrame, Prophet]:
    """Fit on the full series and forecast `weeks` weeks ahead. Returns (forecast, model)."""
    model = make_model(**model_kwargs).fit(series)
    future = model.make_future_dataframe(periods=weeks, freq="W-SUN")
    return model.predict(future), model


def price_signal(fc: pd.DataFrame, last_date, horizon: int = 4, threshold: float = 5.0) -> dict:
    """Traffic-light signal: change of the next `horizon` weeks vs. the model value of the last week."""
    fitted_now = float(fc.loc[fc["ds"] == pd.Timestamp(last_date), "yhat"].iloc[0])
    ahead = fc[fc["ds"] > pd.Timestamp(last_date)].iloc[:horizon]
    change = (ahead["yhat"].mean() / fitted_now - 1) * 100
    if change > threshold:
        signal, actions = "RISING", ["Secure volumes now", "No big promotions", "Raise shelf price step by step"]
    elif change < -threshold:
        signal, actions = "FALLING", ["Plan a promotion", "Order smaller amounts", "No long contracts"]
    else:
        signal, actions = "STABLE", ["Keep regular price", "Standard order volume", "Promotions possible as planned"]
    return {"change_pct": float(change), "signal": signal, "actions": actions, "fitted_now": fitted_now}
