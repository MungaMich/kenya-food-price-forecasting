"""Kenya staple food prices: recent history, forecasts and past accuracy."""

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

DATA = Path(__file__).parent / "data"
SOURCE = "https://data.humdata.org/dataset/wfp-food-prices-for-kenya"
BLUE, ORANGE = "#257de0", "#f47230"

st.set_page_config(page_title="Kenya food price forecasts", page_icon="🌽", layout="centered")


@st.cache_data
def load():
    prices = pd.read_csv(DATA / "prices.csv", parse_dates=["month"])
    forecasts = pd.read_csv(DATA / "forecasts.csv", parse_dates=["origin", "target_month"])
    return prices, forecasts, pd.read_csv(DATA / "accuracy.csv")


def pick(frame, **values):
    for column, value in values.items():
        frame = frame[frame[column] == value]
    return frame


prices, forecasts, accuracy = load()

st.title("Kenya food price forecasts")
st.write(
    "Staple food prices in Kenyan markets, with forecasts 1, 3 and 6 months ahead. "
    "Most markets with regular recent prices are in and around the Kakuma and Dadaab refugee camps."
)

left, middle, right = st.columns(3)
foods = sorted(forecasts["product"].unique())
product = left.selectbox("Food", foods, index=foods.index("Maize, retail"))
options = pick(forecasts, product=product)
market = middle.selectbox("Market", sorted(options["market"].unique()))
options = pick(options, market=market)
commodity = right.selectbox("Type", sorted(options["commodity"].unique()))

chosen = pick(options, commodity=commodity).sort_values("horizon")
history = pick(prices, product=product, market=market, commodity=commodity).set_index("month")["price"]
latest_month, latest_price = history.index[-1], history.iloc[-1]

columns = st.columns(4)
columns[0].metric(f"Latest, {latest_month:%b %Y}", f"KSh {latest_price:.0f}")
columns[0].caption("per kg")
for column, row in zip(columns[1:], chosen.itertuples()):
    column.metric(f"Forecast, {row.target_month:%b %Y}", f"KSh {row.forecast:.0f}")
    column.caption(f"Likely {row.low:.0f} to {row.high:.0f}")

calendar = history.asfreq("MS")
figure = go.Figure()
figure.add_scatter(
    x=calendar.index, y=calendar, mode="lines+markers", name="Recorded price",
    line=dict(color=BLUE, width=2), marker=dict(size=4),
    hovertemplate="%{x|%b %Y}: KSh %{y:.0f}<extra></extra>",
)
figure.add_scatter(
    x=chosen["target_month"], y=chosen["forecast"], mode="markers", name="Forecast and likely range",
    marker=dict(color=ORANGE, size=9),
    error_y=dict(type="data", symmetric=False, array=chosen["high"] - chosen["forecast"],
                 arrayminus=chosen["forecast"] - chosen["low"], color=ORANGE, thickness=2, width=5),
    hovertemplate="%{x|%b %Y}: KSh %{y:.0f}<extra>Forecast</extra>",
)
figure.update_layout(
    height=380, margin=dict(l=0, r=0, t=30, b=0), hovermode="closest",
    legend=dict(orientation="h", y=1.12, x=0),
    yaxis=dict(title="KSh per kg", rangemode="tozero"),
)
st.plotly_chart(figure)
st.caption("Gaps in the line are months with no recorded price.")

with st.expander("How accurate are these forecasts?"):
    st.write(
        "Average error for this food across all markets, for forecasts of January 2024 onwards. "
        "Each forecast used only prices known at the time."
    )
    used = accuracy.merge(chosen[["product", "horizon", "model"]], on=["product", "horizon", "model"])
    simple = pick(accuracy, product=product, model="Last price")[["horizon", "mean"]]
    table = used.merge(simple, on="horizon", suffixes=("", "_simple"))
    st.dataframe(
        pd.DataFrame({
            "Months ahead": table["horizon"],
            "Method shown above": table["model"],
            "Its average error (%)": table["mean"].round(1),
            "Error if prices stayed the same (%)": table["mean_simple"].round(1),
            "Forecasts tested": table["size"],
        }),
        hide_index=True,
    )
    st.write(
        "At 3 and 6 months, no model clearly beat assuming that the price stays the same, "
        "so that is what the app shows. The likely range is wide enough to have held about "
        "80% of past prices for this food."
    )

with st.expander("See the prices as a table"):
    st.dataframe(
        history.rename("KSh per kg").rename_axis("Month").sort_index(ascending=False).reset_index(),
        hide_index=True,
        column_config={"Month": st.column_config.DateColumn(format="MMM YYYY")},
    )

st.divider()
st.caption(
    f"Data: [World Food Programme price database]({SOURCE}), via the Humanitarian Data Exchange, "
    "CC BY-IGO 3.0. Prices were converted to KSh per kg and unlikely values removed. "
    "This is an independent project, not a WFP product. Do not use it alone for buying or aid decisions."
)
