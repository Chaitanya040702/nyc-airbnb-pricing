# NYC Airbnb: what's a fair price, and what does overpricing cost?

Hosts set prices by guesswork. This project estimates a fair nightly price and a usual range for 23,886 active New York listings, then asks: do listings priced outside their range get fewer guests? It includes a price check that any host can run.

**Built with:** Python · pandas · scikit-learn (gradient boosting with quantile ranges)

> Practice project on public data. Not client work.

![Fair price by location](images/price_map.png)

## Summary for a host or property manager

- **Overpriced listings get a third fewer reviews.** Listings priced above their usual range get 0.72 times the reviews of similar listings, against 1.07 for listings within range. Reviews are the closest thing to bookings in this data.
- **Underpriced listings don't win more guests.** The 3,058 listings below their range charge a median $60 against a fair $107, yet get slightly fewer reviews than average (0.95). Some may be charging too little, but the data can't prove it: a cheaper listing may be smaller or plainer in ways it doesn't show.
- **Location and room type set most of the price.** The model is typically off by $22 (22%), against $25 for neighbourhood averages. The remaining spread comes from things the data doesn't hold, such as size, photos and amenities.

![Pricing and reviews](images/pricing_vs_demand.png)

## Check a price

```bash
python src/price_check.py --neighbourhood Williamsburg --room "Entire home/apt" --bedrooms 1 --price 180
```
```
Fair price: $154 a night. Usual range: $110 to $244.
Your price of $180 is within the usual range.
```

`--title` adds the listing's title, which the model reads for words like "studio", "loft" or "luxury". The first run trains the models in about 10 seconds.

## The data

48,895 listings scraped by [Inside Airbnb](http://insideairbnb.com/) in July 2019, as published on [Kaggle](https://www.kaggle.com/datasets/dgomonov/new-york-city-airbnb-open-data).

**Not every listing reflects a working market**, so the analysis keeps 23,886 of them:

| Filter | Listings left |
|---|---|
| All listings | 48,895 |
| Price between $20 and $1,000 a night (drops $0 and $10,000 listings) | 48,602 |
| Minimum stay of 30 nights or less | 47,882 |
| Open for at least one night in the coming year | 30,574 |
| Reviewed in the 12 months before the scrape (active) | 23,886 |

**Bedrooms aren't a column.** They're read from listing titles ("2BR", "studio") and found for 26% of listings.

## How the model was tested

- **Every listing is priced by a model that never saw it, or any other listing from the same host.** Hosts with many listings post near-copies, and letting the model see one copy while testing on another would flatter it.
- **Gradient boosting predicts a typical price, plus a 10th and 90th percentile.** The range should hold 80% of listings and holds 75%, so it's slightly too narrow.
- **Baseline:** the median price for the same neighbourhood and room type.

| Method | Typical error | Within 25% of the listed price |
|---|---|---|
| Neighbourhood and room-type median | $25 (25%) | 51% |
| **Gradient boosting** | **$22 (22%)** | **55%** |

![Predicted against listed price](images/predicted_vs_actual.png)

**Demand is compared fairly.** Each listing's reviews per month are divided by the median for its borough and room type, so Manhattan entire homes are only compared with Manhattan entire homes. Reviews aren't model inputs, so the comparison isn't circular. The size of the gap depends on how it's measured. Overpriced listings get 33% fewer reviews this way, 25% using averages instead of medians, 30% within the same neighbourhood, and 27% after also allowing for minimum stay, host size and availability. Counting only listings with 10 or more reviews gives 23%, and counting total reviews gives 44%.

## Other findings

| Host size | Share of active listings | Median price |
|---|---|---|
| 1 listing | 57% | $125 |
| 2 to 9 listings | 37% | $80 |
| 10 or more listings | 6% | $140 |

## Recommendations for hosts

1. Price within your usual range. Going above it is linked with a third fewer reviews.
2. If you're below the range and fully booked, raise your price in steps and watch bookings.
3. Mention what sets your place apart in the title (studio, loft, view), because guests and the model both read it.

## Limits

- **Listed price, not the price paid.** The data has no discounts, cleaning fees or nights actually booked.
- **Reviews stand in for bookings.** Not every guest leaves one.
- **Correlation, not proof.** Overpriced listings may also differ in ways the data can't see. A host could test it by adjusting price and tracking bookings.
- **New York, July 2019.** Prices and rules have changed since, including tighter short-term rental rules in New York.

## Run it

Download `AB_NYC_2019.csv` from [Kaggle](https://www.kaggle.com/datasets/dgomonov/new-york-city-airbnb-open-data) into `data/`, then:

```bash
pip install -r requirements.txt
python src/run.py    # about 20 seconds
pytest
```

| Path | What it does |
|---|---|
| [`src/prepare.py`](src/prepare.py) | Filters and features read from titles |
| [`src/model.py`](src/model.py) | Price models, ranges and host-grouped testing |
| [`src/run.py`](src/run.py) | Runs everything and draws the charts |
| [`src/price_check.py`](src/price_check.py) | The price check for a single listing |
| [`results/`](results) | Every listing's fair price and range, and summary tables |

## Data

Inside Airbnb, New York City listings, July 2019, via Kaggle (dgomonov). Inside Airbnb data is published under CC BY 4.0.
