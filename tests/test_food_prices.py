import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import food_prices as fp


@pytest.fixture
def prices():
    """Made-up prices, so the tests run without the real file."""
    rng = np.random.default_rng(0)
    months = pd.date_range("2015-01-01", periods=60, freq="MS")
    rows = []
    for market in ["A", "B", "C"]:
        for commodity in ["Maize", "Beans"]:
            level = 50 * np.exp(np.cumsum(rng.normal(0, 0.05, len(months))))
            rows.append(pd.DataFrame({"commodity": commodity, "product": commodity + ", retail",
                                      "market": market, "month": months, "price": level}))
    return pd.concat(rows, ignore_index=True)


@pytest.mark.parametrize("horizon", fp.HORIZONS)
def test_forecasts_do_not_use_the_future(prices, horizon):
    origin = pd.Timestamp("2018-06-01")
    changed = prices.copy()
    changed.loc[changed["month"] > origin, "price"] *= 10

    def forecasts(data):
        rows = fp.rows_for_horizon(fp.build_features(data), horizon)
        return fp.forecast_from(rows, origin, horizon)["forecast"]

    np.testing.assert_allclose(forecasts(prices), forecasts(changed))


def test_missing_months_do_not_shift_the_calendar(prices):
    gap = prices[prices["month"] != "2018-03-01"]
    table = fp.build_features(gap)
    april = table[table["origin"] == "2018-04-01"]
    assert april["change_1"].isna().all()
    assert april["change_3"].notna().all()


def test_last_year_change_uses_the_same_months(prices):
    rows = fp.rows_for_horizon(fp.build_features(prices), 3)
    row = rows[(rows["market"] == "A") & (rows["commodity"] == "Maize") & (rows["origin"] == "2018-06-01")].iloc[0]
    one = prices.query("market == 'A' and commodity == 'Maize'").set_index("month")["price"]
    assert row["last_year_3"] == pytest.approx(np.log(one["2017-09-01"] / one["2017-06-01"]))


@pytest.mark.parametrize("unit, size", [("90 KG", 90), ("KG", 1), ("200 ML", 0.2), ("400 G", 0.4), ("L", 1)])
def test_unit_size(unit, size):
    assert fp.unit_size(unit) == pytest.approx(size)


def test_unknown_units_are_not_guessed():
    assert np.isnan(fp.unit_size("Bunch"))


def test_ranges_use_only_errors_already_seen(prices):
    errors = fp.backtest(fp.build_features(prices), "2017-01-01", horizons=(3,), models=["Last price"])
    changed = errors.copy()
    cutoff = pd.Timestamp("2018-06-01")
    changed.loc[changed["target_month"] > cutoff, "actual"] *= 5
    before, after = (fp.add_intervals(e, min_past=10) for e in (errors, changed))
    early = errors["origin"] <= cutoff
    pd.testing.assert_series_equal(before.loc[early, "width"], after.loc[early, "width"])
    assert before.loc[early, "width"].notna().any()


def test_unlikely_prices_are_flagged_without_looking_ahead(prices):
    month = pd.Timestamp("2017-05-01")
    spot = (prices["month"] == month) & (prices["market"] == "A") & (prices["commodity"] == "Maize")
    odd = prices.copy()
    odd.loc[spot, "price"] = 1
    assert fp.flag_unlikely(odd)[spot].all()
    later = odd.copy()
    later.loc[later["month"] > month, "price"] *= 20
    early = odd["month"] <= month
    pd.testing.assert_series_equal(fp.flag_unlikely(odd)[early], fp.flag_unlikely(later)[early])


def test_latest_forecasts_start_from_each_series_own_last_price(prices):
    late = prices[~((prices["market"] == "A") & (prices["month"] > "2019-11-01"))]
    stale = late[~((late["market"] == "B") & (late["month"] > "2019-01-01"))]
    table = fp.build_features(stale)
    errors = fp.backtest(table, "2018-01-01", horizons=(1,), models=["Last price"])
    result = fp.latest_forecasts(table, errors, {1: "Last price"})
    origins = result.groupby("market")["origin"].unique().to_dict()
    assert origins == {"A": [pd.Timestamp("2019-11-01")], "C": [pd.Timestamp("2019-12-01")]}
    assert (result["low"] < result["forecast"]).all() and (result["forecast"] < result["high"]).all()
