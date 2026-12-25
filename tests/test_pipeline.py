import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from model import errors, segment_median
from prepare import add_features, clean


def listing(**over):
    base = dict(id=1, name="Sunny 2BR loft near subway", host_id=1, host_name="A", neighbourhood_group="Brooklyn",
                neighbourhood="Bushwick", latitude=40.7, longitude=-73.92, room_type="Entire home/apt", price=150,
                minimum_nights=2, number_of_reviews=10, last_review="2019-06-01", reviews_per_month=1.2,
                calculated_host_listings_count=1, availability_365=100)
    base.update(over)
    return base


def test_clean_keeps_only_active_short_stays():
    df = pd.DataFrame([listing(), listing(price=0), listing(price=10000), listing(minimum_nights=90),
                       listing(availability_365=0), listing(last_review="2017-01-01"), listing(last_review=None)])
    out, log = clean(df)
    assert len(out) == 1 and log["listings_left"].tolist()[-1] == 1


def test_text_features():
    f = add_features(pd.DataFrame([listing(), listing(name="Cozy studio"), listing(name="Room 99 bedrooms"), listing(name=None)]))
    assert f["bedrooms"].tolist()[:2] == [2, 0] and pd.isna(f["bedrooms"].iloc[2])
    assert f["loft"].iloc[0] == 1 and f["near_subway"].iloc[0] == 1 and f["cozy"].iloc[1] == 1


def test_segment_median_falls_back_to_room_type():
    train = pd.DataFrame([listing(price=100), listing(price=200, neighbourhood="Harlem")])
    test = pd.DataFrame([listing(neighbourhood="Bushwick"), listing(neighbourhood="Nowhere")])
    assert segment_median(train, test).tolist() == [100, 150]


def test_errors():
    e = errors(pd.Series([100.0, 200.0]), pd.Series([110.0, 100.0]))
    assert e["median_abs_error_usd"] == 55 and e["within_25pct"] == 50
