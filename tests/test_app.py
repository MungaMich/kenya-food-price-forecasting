import sys
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import build_app_data as build
import food_prices as fp


def test_app_shows_every_food():
    app = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=30).run()
    assert not app.exception
    for food in app.selectbox[0].options:
        app.selectbox[0].set_value(food).run()
        assert not app.exception
        assert len(app.metric) >= 4


def test_forecasts_are_complete_and_sensible():
    forecasts = pd.read_csv(ROOT / "app" / "data" / "forecasts.csv")
    assert forecasts.groupby(fp.SERIES)["horizon"].nunique().eq(3).all()
    assert forecasts.notna().all().all()
    assert (0 < forecasts["low"]).all()
    assert (forecasts["low"] <= forecasts["forecast"]).all()
    assert (forecasts["forecast"] <= forecasts["high"]).all()
    assert (forecasts["forecast"] / forecasts["price"]).between(1 / 3, 3).all()


def example(forecast, origin="2026-11-01", target="2026-12-01"):
    return pd.DataFrame({
        "product": ["Maize, retail"], "commodity": ["Maize"], "market": ["A"],
        "origin": pd.to_datetime([origin]), "target_month": pd.to_datetime([target]),
        "price": [50.0], "horizon": [1], "model": ["Last price"], "forecast": [forecast],
        "low": [forecast - 5], "high": [forecast + 5],
    })


def test_log_keeps_the_first_forecast_and_fills_in_the_price():
    prices = pd.DataFrame({"product": ["Maize, retail"], "commodity": ["Maize"], "market": ["A"],
                           "month": pd.to_datetime(["2026-11-01"]), "price": [50.0]})
    log = build.update_log(None, example(50.0), prices)
    assert log["actual"].isna().all()

    later = pd.concat([prices, prices.assign(month=pd.Timestamp("2026-12-01"), price=60.0)])
    revised = pd.concat([example(99.0), example(60.0, "2026-12-01", "2027-01-01")])
    log = build.update_log(log, revised, later)
    assert log["forecast"].tolist() == [50.0, 60.0]
    assert log["actual"].iloc[0] == 60.0 and pd.isna(log["actual"].iloc[1])


def test_incomplete_downloads_are_refused():
    good = pd.DataFrame({"date": pd.date_range("2020-01-01", periods=100), "price": 1.0, "currency": "KES"})
    build.check_download(good, good)
    for bad in [good.head(50), good.drop(columns="price"), good.assign(currency="USD"),
                good.assign(date=good["date"] - pd.DateOffset(years=1))]:
        with pytest.raises(ValueError):
            build.check_download(bad, good)
