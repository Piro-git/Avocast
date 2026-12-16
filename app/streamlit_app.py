"""AvoCast dashboard – run with:  streamlit run app/streamlit_app.py

A simple user interface for category managers: choose region and avocado type,
see the 13-week price forecast, the seasonal pattern and a recommended action.
"""
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from avocast import forecast, load_data, prepare_series, price_signal  # noqa: E402

st.set_page_config(page_title="AvoCast", page_icon="🥑", layout="wide")


@st.cache_data
def get_data():
    return load_data()


@st.cache_data(show_spinner="Training Prophet model …")
def get_forecast(region, avocado_type, weeks):
    series = prepare_series(get_data(), region, avocado_type)
    fc, _ = forecast(series, weeks=weeks)
    return series, fc


df = get_data()
st.title("🥑 AvoCast – Avocado Price Outlook")
st.caption("Weekly avocado price forecast with Prophet · data: Hass Avocado Board via Kaggle (2015–2018)")

with st.sidebar:
    st.header("Settings")
    regions = sorted(df["region"].unique())
    region = st.selectbox("Region", regions, index=regions.index("TotalUS"))
    avocado_type = st.radio("Type", ["conventional", "organic"])
    weeks = st.slider("Forecast horizon (weeks)", 4, 26, 13)

series, fc = get_forecast(region, avocado_type, weeks)
last_date, last_price = series["ds"].max(), series["y"].iloc[-1]
ahead = fc[fc["ds"] > last_date]
sig = price_signal(fc, last_date)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Last actual price", f"${last_price:.2f}", help=f"Week ending {last_date:%d %b %Y}")
c2.metric("Forecast in 4 weeks", f"${ahead['yhat'].iloc[3]:.2f}",
          help=f"80 % range ${ahead['yhat_lower'].iloc[3]:.2f} – ${ahead['yhat_upper'].iloc[3]:.2f}")
c3.metric("Expected change (4 wks)", f"{sig['change_pct']:+.1f} %")
c4.metric("Signal", sig["signal"])

gap = (sig["fitted_now"] / last_price - 1) * 100
if abs(gap) > 10:
    st.warning(f"The model level is {gap:+.0f} % away from the last actual price – trust the direction more than the exact level.")

left, right = st.columns([2, 1])
with left:
    st.subheader("Price history and forecast")
    hist = series[series["ds"] > last_date - pd.Timedelta(weeks=52)].set_index("ds")["y"].rename("actual")
    chart = pd.concat([hist, ahead.set_index("ds")[["yhat", "yhat_lower", "yhat_upper"]]
                      .rename(columns={"yhat": "forecast", "yhat_lower": "lower (80 %)", "yhat_upper": "upper (80 %)"})], axis=1)
    st.line_chart(chart, y_label="USD per avocado")
with right:
    st.subheader("Recommended actions")
    for a in sig["actions"]:
        st.markdown(f"- {a}")
    st.subheader("Seasonal effect per month")
    hist_fc = fc[fc["ds"] <= last_date]
    st.bar_chart(hist_fc.groupby(hist_fc["ds"].dt.month)["yearly"].mean().rename("USD"), x_label="month")

with st.expander("Forecast table"):
    st.dataframe(ahead[["ds", "yhat", "yhat_lower", "yhat_upper"]].round({"yhat": 2, "yhat_lower": 2, "yhat_upper": 2}), hide_index=True)
st.caption("Signal rule: average forecast of the next 4 weeks vs. current model value – above +5 % RISING, below −5 % FALLING, otherwise STABLE.")
