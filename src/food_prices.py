"""Data preparation, forecasting models and rolling-origin evaluation.

Every forecast is made from an "origin" month and may only use prices up to and
including that month. The tests in tests/ check this.
"""

import re

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

HORIZONS = (1, 3, 6)
SERIES = ["product", "commodity", "market"]

# WFP splits each staple into several names. Series keep their own name, and
# share a product label so the models can learn across them.
STAPLES = {
    "Maize": "Maize", "Maize (white)": "Maize", "Maize (white, dry)": "Maize",
    "Maize flour": "Maize flour",
    "Beans": "Beans", "Beans (dry)": "Beans", "Beans (dolichos)": "Beans",
    "Beans (rosecoco)": "Beans", "Beans (yellow)": "Beans",
    "Rice": "Rice", "Rice (aromatic)": "Rice",
    "Wheat flour": "Wheat flour",
    "Potatoes (Irish)": "Potatoes", "Potatoes (Irish, white)": "Potatoes",
    "Sorghum": "Sorghum",
}
NUMBERS = [
    "change_1", "change_3", "change_6", "change_12",
    "gap_to_recent_average", "gap_to_year_average", "gap_to_other_markets", "season_sin", "season_cos",
]
CATEGORIES = ["product", "market"]


# --- Data ---


def load_raw(path):
    """Read the WFP file as published, dropping the row of HXL tags if present."""
    raw = pd.read_csv(path, dtype=str)
    raw = raw[~raw["date"].str.startswith("#")].copy()
    raw["date"] = pd.to_datetime(raw["date"])
    raw["price"] = pd.to_numeric(raw["price"])
    return raw.reset_index(drop=True)


def unit_size(unit):
    """Kilograms or litres in one unit: '90 KG' -> 90, '200 ML' -> 0.2."""
    match = re.fullmatch(r"\s*([\d.]*)\s*(KG|G|L|ML)\s*", str(unit).upper())
    if not match:
        return np.nan
    amount = float(match[1]) if match[1] else 1.0
    return amount * {"KG": 1, "L": 1, "G": 0.001, "ML": 0.001}[match[2]]


def monthly_prices(raw):
    """One price per kg for each staple, market and month."""
    data = raw[raw["commodity"].isin(STAPLES) & (raw["price"] > 0)].copy()
    data["price"] = data["price"] / data["unit"].map(unit_size)
    data = data.dropna(subset=["price"])
    data["product"] = data["commodity"].map(STAPLES) + ", " + data["pricetype"].str.lower()
    data["market"] = data["market"].str.replace("Daadab", "Dadaab")
    data["month"] = data["date"].dt.to_period("M").dt.to_timestamp()
    return data.groupby(SERIES + ["month"], as_index=False)["price"].median()


def flag_unlikely(prices, factor=3, min_prices=5):
    """Mark prices over 3 times, or under a third of, the product's usual level.

    The usual level is the median over all markets in the 12 months up to and
    including that month, so later prices never affect the decision.
    """
    flags = pd.Series(False, index=prices.index)
    for (_, month), now in prices.groupby(["product", "month"]):
        product = now["product"].iloc[0]
        window = prices[(prices["product"] == product) & (prices["month"] <= month)
                        & (prices["month"] > month - pd.DateOffset(months=12))]
        if len(window) >= min_prices:
            ratio = now["price"] / window["price"].median()
            flags[now.index] = (ratio > factor) | (ratio < 1 / factor)
    return flags


def long_series(prices, min_months=36):
    """Keep series with enough months to forecast and test."""
    months = prices.groupby(SERIES)["month"].transform("nunique")
    return prices[months >= min_months].reset_index(drop=True)


# --- Features: everything known at the origin month ---


def build_features(prices):
    """One row per series and origin month, with features and future prices.

    Prices are put on a full monthly calendar first, so "3 months ago" always
    means three calendar months, even where months are missing.
    """
    wide = prices.pivot(index="month", columns=SERIES, values="price").asfreq("MS")
    logs = np.log(wide)
    parts = {"log_price": logs}
    for lag in (1, 3, 6, 12):
        parts[f"change_{lag}"] = logs - logs.shift(lag)
    parts["gap_to_recent_average"] = logs - logs.rolling(3, min_periods=1).mean()
    parts["gap_to_year_average"] = logs - logs.rolling(12, min_periods=6).mean()
    parts["gap_to_other_markets"] = logs - logs.T.groupby(level="product").transform("median").T
    for horizon in HORIZONS:
        parts[f"actual_{horizon}"] = wide.shift(-horizon)
        parts[f"last_year_{horizon}"] = logs.shift(12 - horizon) - logs.shift(12)
    table = pd.concat({k: v.stack(SERIES, future_stack=True) for k, v in parts.items()}, axis=1)
    table = table.dropna(subset=["log_price"]).reset_index().rename(columns={"month": "origin"})
    table["price"] = np.exp(table["log_price"])
    return table


def rows_for_horizon(table, horizon):
    """Add the season of the month being forecast, and the value to learn."""
    rows = table.copy()
    rows["target_month"] = rows["origin"] + pd.DateOffset(months=horizon)
    angle = 2 * np.pi * rows["target_month"].dt.month / 12
    rows["season_sin"], rows["season_cos"] = np.sin(angle), np.cos(angle)
    rows["actual"] = rows[f"actual_{horizon}"]
    rows["future_change"] = np.log(rows["actual"]) - rows["log_price"]
    return rows


# --- Models: each predicts the log price change over the horizon ---


def ridge_model():
    numbers = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    prepare = ColumnTransformer(
        [("numbers", numbers, NUMBERS),
         ("categories", OneHotEncoder(handle_unknown="ignore"), CATEGORIES)]
    )
    return make_pipeline(prepare, Ridge(alpha=10))


def boosting_model():
    prepare = ColumnTransformer(
        [("numbers", "passthrough", NUMBERS),
         ("categories", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORIES)]
    )
    model = HistGradientBoostingRegressor(
        loss="absolute_error", max_iter=150, learning_rate=0.05,
        max_leaf_nodes=15, min_samples_leaf=40, early_stopping=False, random_state=0,
    )
    return make_pipeline(prepare, model)


LEARNED = {"Ridge regression": ridge_model, "Gradient boosting": boosting_model}
SIMPLE = ["Last price", "3-month average", "Last year's change"]
MODELS = SIMPLE + list(LEARNED)


def forecast_from(rows, origin, horizon, models=MODELS):
    """Forecast every series from one origin, training only on known outcomes."""
    known = rows[(rows["target_month"] <= origin) & rows["future_change"].notna()]
    now = rows[rows["origin"] == origin]
    out = []
    for name in models:
        if name == "Last price":
            change = np.zeros(len(now))
        elif name == "3-month average":
            change = -now["gap_to_recent_average"].to_numpy()
        elif name == "Last year's change":
            change = now[f"last_year_{horizon}"].fillna(0).to_numpy()
        else:
            fitted = LEARNED[name]().fit(known[NUMBERS + CATEGORIES], known["future_change"])
            change = fitted.predict(now[NUMBERS + CATEGORIES])
        result = now[SERIES + ["origin", "target_month", "price", "actual"]].copy()
        result["horizon"], result["model"] = horizon, name
        result["forecast"] = now["price"].to_numpy() * np.exp(change)
        out.append(result)
    return pd.concat(out, ignore_index=True)


# --- Evaluation ---


def backtest(table, first_target, last_target=None, horizons=HORIZONS, models=MODELS):
    """Forecast each target month in turn, refitting at every origin."""
    results = []
    last_target = pd.Timestamp(last_target or table["origin"].max())
    for horizon in horizons:
        rows = rows_for_horizon(table, horizon)
        for target in pd.date_range(first_target, last_target, freq="MS"):
            origin = target - pd.DateOffset(months=horizon)
            if (rows["origin"] == origin).any():
                results.append(forecast_from(rows, origin, horizon, models))
    result = pd.concat(results, ignore_index=True).dropna(subset=["actual"])
    result["pct_error"] = 100 * (result["forecast"] / result["actual"] - 1).abs()
    return result.reset_index(drop=True)


def parallel_backtest(table, first_target, last_target=None):
    """Run each horizon in its own process. Takes well under a minute."""
    jobs = (delayed(backtest)(table, first_target, last_target, (h,)) for h in HORIZONS)
    return pd.concat(Parallel(n_jobs=len(HORIZONS))(jobs), ignore_index=True)


def bootstrap_difference(errors, model, baseline="Last price", block=6, draws=4000, seed=42):
    """Mean error of `model` minus `baseline`, with a 95% interval.

    Whole months are resampled in blocks, because prices in different markets
    and neighbouring months move together.
    """
    monthly = errors.pivot_table(index="target_month", columns="model", values="pct_error")
    difference = (monthly[model] - monthly[baseline]).dropna().to_numpy()
    size = len(difference)
    block = min(block, size)
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, size - block + 1, size=(draws, int(np.ceil(size / block))))
    index = (starts[:, :, None] + np.arange(block)).reshape(draws, -1)[:, :size]
    low, high = np.percentile(difference[index].mean(axis=1), [2.5, 97.5])
    return difference.mean(), low, high


def add_intervals(errors, level=0.8, min_past=30):
    """Add ranges sized from each product's own past forecast errors.

    For a forecast made at an origin, only errors already observed by that
    origin are used.
    """
    errors = errors.copy()
    errors["log_error"] = (np.log(errors["actual"]) - np.log(errors["forecast"])).abs()
    errors["width"] = np.nan
    for _, group in errors.groupby(["product", "horizon", "model"]):
        for origin, now in group.groupby("origin"):
            past = group.loc[group["target_month"] <= origin, "log_error"]
            if len(past) >= min_past:
                errors.loc[now.index, "width"] = past.quantile(level)
    errors["low"] = errors["forecast"] * np.exp(-errors["width"])
    errors["high"] = errors["forecast"] * np.exp(errors["width"])
    errors["covered"] = errors["actual"].between(errors["low"], errors["high"]).where(errors["width"].notna())
    return errors


# --- Forecasts for the app ---


def latest_forecasts(table, errors, methods, level=0.8, recent_months=3):
    """Forecast each series from its latest price, if that price is recent.

    `methods` gives the model to use at each horizon. Ranges come from the
    backtest errors of that model for the same product and horizon.
    """
    latest = table.groupby(SERIES)["origin"].transform("max")
    first_origin = table["origin"].max() - pd.DateOffset(months=recent_months - 1)
    out = []
    for horizon, model in methods.items():
        rows = rows_for_horizon(table, horizon)
        for origin in sorted(latest[latest >= first_origin].unique()):
            current = table.loc[(latest == origin) & (table["origin"] == origin), SERIES]
            out.append(forecast_from(rows, origin, horizon, [model]).merge(current, on=SERIES))
    result = pd.concat(out, ignore_index=True).drop(columns="actual")

    used = errors[errors["model"] == errors["horizon"].map(methods)]
    log_error = (np.log(used["actual"]) - np.log(used["forecast"])).abs()
    width = log_error.groupby([used["product"], used["horizon"]]).quantile(level).rename("width")
    result = result.merge(width.reset_index(), on=["product", "horizon"], how="left")
    result["low"] = result["forecast"] * np.exp(-result["width"])
    result["high"] = result["forecast"] * np.exp(result["width"])
    return result.drop(columns="width")
