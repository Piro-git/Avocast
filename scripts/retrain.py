"""Weekly retraining job (run by GitHub Actions, see .github/workflows/retrain.yml).

Retrains the Prophet model on the latest data and writes the 13-week forecast and the
business signal to outputs/. With live data (e.g. new Hass Avocado Board figures) the
forecast would change every week; with the static Kaggle file it stays the same.
"""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from avocast import forecast, load_data, prepare_series, price_signal  # noqa: E402

OUT = ROOT / "outputs"


def main(region: str = "TotalUS", avocado_type: str = "conventional", weeks: int = 13) -> None:
    series = prepare_series(load_data(), region, avocado_type)
    fc, _ = forecast(series, weeks=weeks)
    last = series["ds"].max()
    ahead = fc[fc["ds"] > last][["ds", "yhat", "yhat_lower", "yhat_upper"]].round({"yhat": 3, "yhat_lower": 3, "yhat_upper": 3})
    sig = price_signal(fc, last)

    OUT.mkdir(exist_ok=True)
    ahead.to_csv(OUT / "latest_forecast.csv", index=False)
    (OUT / "latest_signal.json").write_text(json.dumps({
        "region": region, "type": avocado_type, "data_until": str(last.date()),
        "last_actual_price": round(float(series["y"].iloc[-1]), 3),
        "change_next_4_weeks_pct": round(sig["change_pct"], 1), "signal": sig["signal"],
        "actions": sig["actions"], "retrained_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"),
    }, indent=2))
    print(f"Forecast written for {region}/{avocado_type}: signal {sig['signal']} ({sig['change_pct']:+.1f} %)")


if __name__ == "__main__":
    main()
