# Case study: how should New York Airbnb hosts set their prices?

**Pricing strategy · Short-term rentals**

> Practice project on public data. Not client work.

## The answer

**Price inside the usual range for your area and room type. Going above it is linked with a third fewer reviews, and going below it doesn't bring more.**

- **Overpricing goes with less demand.** Listings above their range get 0.72 times the reviews of similar listings, against 1.07 for listings within range.
- **Low prices may leave money behind.** 3,058 listings charge a median $60 against a fair $107, yet get slightly fewer reviews than average (0.95).
- **Hosts can check their own price** with the tool below.

## The business question

Hosts set prices by guesswork. What is a fair price, and what does it cost to get it wrong? I broke that into three questions:

1. What sets the price of a listing?
2. Do overpriced listings get fewer guests?
3. Do cheap listings get more?

The data doesn't show bookings, so I used reviews as the closest thing to them.

## What I found

### 1. Location and room type set most of the price

I estimated a fair nightly price and a usual range for 23,886 active listings. The model is typically off by $22 (22%), against $25 for neighbourhood averages. The rest comes from things the data doesn't hold, such as size, photos and amenities.

![Fair price by location](images/price_map.png)

### 2. Overpriced listings get a third fewer reviews

![Pricing and reviews](images/pricing_vs_demand.png)

The size of the gap depends on how it's measured: from 23% to 44% across the checks described [below](#how-i-did-it).

### 3. Cheap listings don't get more

Some may be charging too little, but the data can't prove it: a cheaper listing may be smaller or plainer in ways it doesn't show.

### The biggest hosts charge the most

| Host size | Share of active listings | Median price |
|---|---|---|
| 1 listing | 57% | $125 |
| 2 to 9 listings | 37% | $80 |
| 10 or more listings | 6% | $140 |

## The options

| Option | For | Against |
|---|---|---|
| Price above the range | More money per night | Linked with a third fewer reviews |
| Price below the range | Feels safer | No sign of extra demand |
| **Price within the range, then test (my pick)** | Reviews hold up at 1.07 times similar listings | Needs a check now and then |

## What I recommend

1. Price within your usual range. Going above it is linked with a third fewer reviews.
2. If you're below the range and fully booked, raise your price in steps and watch bookings.
3. Mention what sets your place apart in the title (studio, loft, view), because guests and the model both read it.

## Check a price

```bash
python src/price_check.py --neighbourhood Williamsburg --room "Entire home/apt" --bedrooms 1 --price 180
```
```
Fair price: $154 a night. Usual range: $110 to $244.
Your price of $180 is within the usual range.
```

`--title` adds the listing's title, which the model reads for words like "studio", "loft" or "luxury". The first run trains the models in about 10 seconds.

## Risks

| Risk | What it could change | How to check |
|---|---|---|
| This is correlation, not proof. Overpriced listings may also differ in ways the data can't see | Cutting the price may not bring guests back | Adjust one price and track bookings |
| Reviews stand in for bookings, and not every guest leaves one | The demand gap could be larger or smaller | Use real booking data |
| Listed price, not the price paid. There are no discounts or cleaning fees | The fair price could be off | Use prices guests paid |
| New York, July 2019. Prices and rules have changed since, including tighter short-term rental rules | The dollar figures are out of date | Rerun on current listings |

## How I did it

### The data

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

### How the model was tested

- **Every listing is priced by a model that never saw it, or any other listing from the same host.** Hosts with many listings post near-copies, and letting the model see one copy while testing on another would flatter it.
- **Gradient boosting predicts a typical price, plus a 10th and 90th percentile.** The range should hold 80% of listings and holds 75%, so it's slightly too narrow.
- **Baseline:** the median price for the same neighbourhood and room type.

| Method | Typical error | Within 25% of the listed price |
|---|---|---|
| Neighbourhood and room-type median | $25 (25%) | 51% |
| **Gradient boosting** | **$22 (22%)** | **55%** |

![Predicted against listed price](images/predicted_vs_actual.png)

**Demand is compared fairly.** Each listing's reviews per month are divided by the median for its borough and room type, so Manhattan entire homes are only compared with Manhattan entire homes. Reviews aren't model inputs, so the comparison isn't circular. The size of the gap depends on how it's measured. Overpriced listings get 33% fewer reviews this way, 25% using averages instead of medians, 30% within the same neighbourhood, and 27% after also allowing for minimum stay, host size and availability. Counting only listings with 10 or more reviews gives 23%, and counting total reviews gives 44%.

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

**Tools:** Python, pandas, scikit-learn (gradient boosting with quantile ranges)

## Data

Inside Airbnb, New York City listings, July 2019, via Kaggle (dgomonov). Inside Airbnb data is published under CC BY 4.0.
