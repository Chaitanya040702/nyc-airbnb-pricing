"""Check a listing's price against similar NYC listings.

  python src/price_check.py --neighbourhood Williamsburg --room "Entire home/apt" --bedrooms 1 --price 180
  python src/price_check.py --neighbourhood Harlem --room "Private room" --price 75 --title "Cozy room near subway"
"""
import argparse
from pathlib import Path

import joblib
import pandas as pd

from model import fit_all, predict
from prepare import KEYWORDS, add_features, clean, load

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "models/price_models.joblib"


def models_and_places():
    if CACHE.exists():
        return joblib.load(CACHE)
    df, _ = clean(load())
    places = df.groupby("neighbourhood").agg(neighbourhood_group=("neighbourhood_group", "first"),
                                             latitude=("latitude", "median"), longitude=("longitude", "median"))
    saved = {"models": fit_all(df), "places": places}
    CACHE.parent.mkdir(exist_ok=True)
    joblib.dump(saved, CACHE)
    return saved


def check(neighbourhood, room, price=None, bedrooms=None, minimum_nights=2, title="", host_listings=1, saved=None):
    saved = saved or models_and_places()
    places = saved["places"]
    if neighbourhood not in places.index:
        close = [n for n in places.index if neighbourhood.lower() in n.lower()]
        raise ValueError(f"Unknown neighbourhood '{neighbourhood}'. Did you mean: {', '.join(close[:5]) or 'see results/listing_prices.csv'}")
    row = add_features(pd.DataFrame([{"name": title, "room_type": room, "neighbourhood": neighbourhood,
                                      "minimum_nights": minimum_nights, "calculated_host_listings_count": host_listings,
                                      **places.loc[neighbourhood].to_dict()}]))
    if bedrooms is not None:
        row["bedrooms"] = bedrooms
    p = predict(saved["models"], row).iloc[0]
    verdict = None
    if price is not None:
        verdict = "below the usual range" if price < p["low"] else "above the usual range" if price > p["high"] else "within the usual range"
    return {"fair_price": round(p["typical"]), "range_low": round(p["low"]), "range_high": round(p["high"]), "verdict": verdict}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--neighbourhood", required=True)
    ap.add_argument("--room", required=True, choices=["Entire home/apt", "Private room", "Shared room"])
    ap.add_argument("--price", type=float)
    ap.add_argument("--bedrooms", type=int)
    ap.add_argument("--min-nights", type=int, default=2)
    ap.add_argument("--title", default="")
    a = ap.parse_args()
    r = check(a.neighbourhood, a.room, a.price, a.bedrooms, a.min_nights, a.title)
    print(f"Fair price: ${r['fair_price']} a night. Usual range: ${r['range_low']} to ${r['range_high']}.")
    if r["verdict"]:
        print(f"Your price of ${a.price:.0f} is {r['verdict']}.")
