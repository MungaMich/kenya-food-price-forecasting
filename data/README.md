# Data

`wfp_food_prices_ken.csv` is the World Food Programme (WFP) food price file for Kenya, unchanged from the published version. It has 30,107 prices from January 2006 to November 2026.

- **Source:** [Kenya - Food Prices](https://data.humdata.org/dataset/wfp-food-prices-for-kenya), Humanitarian Data Exchange, downloaded 27 December 2026
- **Licence:** [Creative Commons Attribution for Intergovernmental Organisations 3.0](http://creativecommons.org/licenses/by/3.0/igo/legalcode)

| Column used | Meaning |
| --- | --- |
| date | Date of the price, always the 15th of the month |
| market | Market name |
| commodity | Food item |
| unit | What the price is for, such as `KG` or `90 KG` |
| pricetype | Retail or wholesale |
| price | Price in Kenyan shillings for that unit |

The analysis converts prices to KSh per kg, keeps staple foods, and removes 11 unlikely values. The files in `app/data/` are derived from the same source.

This copy stays fixed so the notebook results can be reproduced. The app uses newer prices, fetched each month by `python src/build_app_data.py --download`.
