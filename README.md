# Forecasting staple food prices in Kenya

Can food prices in Kenyan markets be forecast better than by assuming they stay the same? **One month ahead, yes, by a little. At 3 and 6 months, no method I tried clearly could.** This project tests that on World Food Programme data and puts the forecasts in a small [web app](https://kenya-food-prices.streamlit.app/).

![Change in forecast error against the last price, by model and months ahead](images/model_vs_last_price.png)

*Points left of zero beat the last recorded price. Bars are 95% intervals.*

## The app

**[Open the live app](https://kenya-food-prices.streamlit.app/)**

Pick a food and a market to see its price history, forecasts with likely ranges, and how accurate past forecasts were.

Each month, a [scheduled job](.github/workflows/refresh.yml) downloads the latest prices, rebuilds the forecasts, checks them and updates the app. Every published forecast is kept and scored once the real price arrives.

![The web app showing retail maize prices and forecasts](images/app.png)

## Why it matters

Traders, county governments and aid agencies plan around food prices. A forecast is only useful to them if it beats the simplest guess, and if it is honest about how wrong it could be.

## What I did

- Cleaned 20 years of prices recorded in different units and under changing item names.
- Compared five methods on 123 price series, from "no change" to gradient boosting.
- Made every forecast using only prices known at the time, refitting the models each month.
- Compared methods on 2022 to 2023, then tested them on January 2024 to November 2026.

## Results

These results use the copy of the data in `data/`, which does not change with the monthly updates.

Average error as a percentage of the actual price, January 2024 to November 2026. Lower is better.

| Months ahead | Last price | 3-month average | Last year's change | Ridge regression | Gradient boosting |
| --- | --- | --- | --- | --- | --- |
| 1 | 8.2 | 8.8 | 12.1 | 8.2 | **7.9** |
| 3 | 11.8 | **11.2** | 16.6 | 11.9 | 11.3 |
| 6 | 14.1 | **13.8** | 19.5 | 16.7 | 15.0 |

- **The 1-month gain is small.** It is about 0.4 percentage points, and comes from retail prices. Wholesale maize, beans and potatoes did not improve.
- **The 6-month winner on 2022 to 2023 failed the test.** Ridge regression looked best while prices were climbing, then forecast about 20% too high on average in 2024, when they fell.
- **The app uses the simple method where models did not help.** It shows gradient boosting for 1 month and the last price for 3 and 6 months. I made that choice after seeing the test results, so it still needs checking on new prices.

## Limits

- Of the 17 markets with regular prices since 2024, 12 are in and around the Kakuma and Dadaab refugee camps. The results may not hold for the rest of Kenya.
- Many markets have missing months.
- Rainfall, fuel prices, exchange rates and trade policy are not included.

## Run it yourself

Needs Python 3.12 or later.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest
streamlit run app/streamlit_app.py
jupyter notebook notebooks/kenya_food_price_forecasting.ipynb
```

## Files

| Path | Contents |
| --- | --- |
| `notebooks/kenya_food_price_forecasting.ipynb` | The full analysis with explanations |
| `src/food_prices.py` | Data cleaning, models and evaluation |
| `src/build_app_data.py` | Rebuilds the files the app reads |
| `.github/workflows/refresh.yml` | The monthly update |
| `app/streamlit_app.py` | The web app |
| `tests/` | Checks, including that no forecast uses future prices |
| `data/` | The WFP data, its source and licence |

## Licence and data credit

The code is under the [MIT licence](LICENSE). The files in `data/` and `app/data/` come from the data below and keep its licence.

[World Food Programme price database](https://data.humdata.org/dataset/wfp-food-prices-for-kenya), via the Humanitarian Data Exchange, licensed CC BY-IGO 3.0. This is an independent project, not a WFP product.
