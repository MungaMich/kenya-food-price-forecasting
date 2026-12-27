"""Rebuild the small files the web app reads.

    python src/build_app_data.py              # from the copy of the data in data/
    python src/build_app_data.py --download   # from the latest WFP file

The copy in data/ is never changed, so the notebook and README results stay
reproducible. GitHub runs the --download version every month.
"""

import argparse
import hashlib
import tempfile
import urllib.request
from pathlib import Path

import pandas as pd

import food_prices as fp

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = ROOT / "data" / "wfp_food_prices_ken.csv"
FOLDER = ROOT / "app" / "data"
LATEST_URL = (
    "https://data.humdata.org/dataset/e0d3fba6-f9a2-45d7-b949-140c455197ff/"
    "resource/517ee1bf-2437-4f8c-aa1b-cb9925b9d437/download/wfp_food_prices_ken.csv"
)

# The boosting model is used only where it clearly beat the last price in the
# 2024 to 2026 test. See section 5 of the notebook.
METHODS = {1: "Gradient boosting", 3: "Last price", 6: "Last price"}


def check_download(new, snapshot):
    """Stop if the new file looks incomplete, so bad data never reaches the app."""
    missing = set(snapshot.columns) - set(new.columns)
    if missing:
        raise ValueError(f"The new file has no column {sorted(missing)}")
    if len(new) < 0.95 * len(snapshot):
        raise ValueError(f"The new file has {len(new):,} prices, fewer than the {len(snapshot):,} expected")
    if new["date"].max() < snapshot["date"].max():
        raise ValueError(f"The new file ends in {new['date'].max():%B %Y}, before the copy in data/")
    if set(new["currency"]) != {"KES"}:
        raise ValueError("The new file has prices that are not in Kenyan shillings")


def update_log(log, forecasts, prices):
    """Add new forecasts to the record, and fill in prices that have since arrived.

    The first forecast made for a series, origin and horizon is kept as it was,
    so the record shows what the app really said.
    """
    key = fp.SERIES + ["origin", "horizon"]
    combined = forecasts if log is None else pd.concat([log.drop(columns="actual"), forecasts])
    combined = combined.drop_duplicates(key, keep="first")
    actual = prices.rename(columns={"month": "target_month", "price": "actual"})
    combined = combined.merge(actual, on=fp.SERIES + ["target_month"], how="left")
    return combined.sort_values(["origin", "horizon"] + fp.SERIES).reset_index(drop=True)


def build(path):
    prices = fp.monthly_prices(fp.load_raw(path))
    prices = fp.long_series(prices[~fp.flag_unlikely(prices)])
    table = fp.build_features(prices)
    errors = fp.parallel_backtest(table, "2022-01-01")
    forecasts = fp.latest_forecasts(table, errors, METHODS)

    shown = forecasts[fp.SERIES].drop_duplicates()
    history = prices.merge(shown, on=fp.SERIES)
    history = history[history["month"] >= "2021-01-01"]
    test = errors[errors["target_month"] >= "2024-01-01"]
    accuracy = test.groupby(["product", "horizon", "model"])["pct_error"].agg(["mean", "size"]).reset_index()

    log_path = FOLDER / "forecast_log.csv"
    log = pd.read_csv(log_path, parse_dates=["origin", "target_month"]) if log_path.exists() else None
    log = update_log(log, forecasts, prices)

    FOLDER.mkdir(parents=True, exist_ok=True)
    for name, frame in {"prices": history, "forecasts": forecasts, "accuracy": accuracy, "forecast_log": log}.items():
        frame.to_csv(FOLDER / f"{name}.csv", index=False, float_format="%.2f")
    print(f"{len(shown)} price series, latest month {table['origin'].max():%B %Y}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--download", action="store_true", help="use the latest WFP file")
    if not parser.parse_args().download:
        build(SNAPSHOT)
        return

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "prices.csv"
        with urllib.request.urlopen(LATEST_URL, timeout=120) as response:
            path.write_bytes(response.read())
        fingerprint = hashlib.sha256(path.read_bytes()).hexdigest()
        marker = FOLDER / "source_sha256.txt"
        if marker.exists() and marker.read_text().strip() == fingerprint:
            print("The WFP file has not changed since the last refresh")
            return
        check_download(fp.load_raw(path), fp.load_raw(SNAPSHOT))
        build(path)
        marker.write_text(fingerprint + "\n")


if __name__ == "__main__":
    main()
