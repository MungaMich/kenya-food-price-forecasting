"""Rebuild the small files the web app reads. Run after updating the data.

    python src/build_app_data.py
"""

from pathlib import Path

import food_prices as fp

ROOT = Path(__file__).resolve().parents[1]

# The boosting model is used only where it clearly beat the last price in the
# 2024 to 2026 test. See section 5 of the notebook.
METHODS = {1: "Gradient boosting", 3: "Last price", 6: "Last price"}


def main():
    prices = fp.monthly_prices(fp.load_raw(ROOT / "data" / "wfp_food_prices_ken.csv"))
    prices = fp.long_series(prices[~fp.flag_unlikely(prices)])
    table = fp.build_features(prices)
    errors = fp.parallel_backtest(table, "2022-01-01")
    forecasts = fp.latest_forecasts(table, errors, METHODS)

    shown = forecasts[fp.SERIES].drop_duplicates()
    history = prices.merge(shown, on=fp.SERIES)
    history = history[history["month"] >= "2021-01-01"]
    test = errors[errors["target_month"] >= "2024-01-01"]
    accuracy = test.groupby(["product", "horizon", "model"])["pct_error"].agg(["mean", "size"]).reset_index()

    folder = ROOT / "app" / "data"
    folder.mkdir(parents=True, exist_ok=True)
    history.to_csv(folder / "prices.csv", index=False, float_format="%.2f")
    forecasts.to_csv(folder / "forecasts.csv", index=False, float_format="%.2f")
    accuracy.to_csv(folder / "accuracy.csv", index=False, float_format="%.2f")
    print(f"{len(shown)} price series, latest month {table['origin'].max():%B %Y}")


if __name__ == "__main__":
    main()
