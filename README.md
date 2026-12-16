# 🥑 AvoCast – Weekly U.S. Avocado Price Forecasting with Prophet

[![CI](../../actions/workflows/ci.yml/badge.svg)](../../actions/workflows/ci.yml)
[![Weekly retraining](../../actions/workflows/retrain.yml/badge.svg)](../../actions/workflows/retrain.yml)

Project for the course **DLBAIBEPAIPC01 – Project: AI Product Commercialisation** (IU Internationale Hochschule), Task 2 "AvoCast".

AvoCast forecasts the weekly average price of conventional Hass avocados in the U.S. (`TotalUS`) with
[Prophet](https://facebook.github.io/prophet/) and turns the forecast into pricing, promotion and purchasing
recommendations for food retailers.

![Streamlit app](docs/figures/streamlit_app.png)

## Results

Test set = last 20 % of the weeks (Aug 2017 – Mar 2018). Settings were tuned with cross-validation on the training data only.

| Model | MAE (USD) | MAPE |
|---|---|---|
| Naive (price of last week) | 0.214 | 18.2 % |
| Seasonal naive (same week last year) | 0.204 | 15.4 % |
| Prophet, default settings | 0.182 | 15.2 % |
| **Prophet, tuned (+ Super Bowl holiday)** | **0.154** | **11.4 %** |

Key business insight: prices are about USD 0.14 below trend in February and USD 0.17 above trend in October →
plan promotions in Q1 (especially around the Super Bowl), secure prices and volumes before late summer.

## Repository structure

```
├── notebooks/AvoCast_Prophet_Forecast.ipynb   # main analysis (EDA, Prophet, evaluation, dashboard sketch)
├── src/avocast/pipeline.py                    # reusable pipeline: data prep, model, forecast, signal
├── app/streamlit_app.py                       # user interface for category managers
├── scripts/retrain.py                         # retraining job -> outputs/latest_forecast.csv + signal
├── tests/                                     # pytest: data checks, quality gate, app smoke test
├── .github/workflows/ci.yml                   # CI: tests + notebook execution on every push
├── .github/workflows/retrain.yml              # scheduled weekly retraining
├── data/avocado.csv                           # Kaggle "Avocado Prices" dataset (see data/README.md)
├── outputs/                                   # latest forecast written by the retraining job
└── docs/figures/                              # Lean Canvas, planning board, dashboard sketch, app screenshot
```

## How to run

```bash
pip install -r requirements.txt

jupyter notebook notebooks/AvoCast_Prophet_Forecast.ipynb   # analysis (Run All, ~1 min)
streamlit run app/streamlit_app.py                         # dashboard in the browser
pytest -q                                                  # tests
python scripts/retrain.py                                  # retrain + write forecast
```

## MLOps

| Component | What it does |
|---|---|
| **CI** (`ci.yml`) | On every push: installs dependencies, runs all tests and executes the notebook end to end. |
| **Quality gate** (`tests/test_pipeline.py`) | The build fails if the tuned model is no longer better than the seasonal naive rule. |
| **Scheduled retraining** (`retrain.yml`) | Every Monday the model is retrained and the newest forecast and signal are committed to `outputs/`. With the static Kaggle file the result stays the same; with live Hass Avocado Board data it would update weekly. |
| **User interface** (`streamlit_app.py`) | Region, type and horizon can be chosen; shows forecast, uncertainty, seasonal effect and recommended actions. |

## Data

Kiggins, J. (2018). *Avocado prices* [Data set]. Kaggle. https://www.kaggle.com/datasets/neuromusic/avocado-prices – based on retail scan data of the Hass Avocado Board.

## Use of AI tools

Claude (Anthropic) was used to understand the technical side of Prophet and of working with the dataset and to help writing the code. All results were run, checked, written and interpreted by the author.
