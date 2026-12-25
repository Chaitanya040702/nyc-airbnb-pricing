"""Load the listings, keep the ones whose price reflects a working short-stay market, and add simple text features."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/AB_NYC_2019.csv"
SCRAPED = pd.Timestamp("2019-07-08")  # date of the newest review in the file

KEYWORDS = {"luxury": r"luxur", "studio": r"studio", "loft": r"loft", "view": r"view", "penthouse": r"penthouse",
            "cozy": r"coz", "spacious": r"spacious|huge|large", "townhouse": r"townhouse|brownstone",
            "near_subway": r"subway|train|metro", "private_bath": r"private bath"}
CATEGORICAL = ["room_type", "neighbourhood_group", "neighbourhood"]
NUMERIC = ["latitude", "longitude", "bedrooms", "minimum_nights", "calculated_host_listings_count", *KEYWORDS]


def load(path=RAW):
    if not path.exists():
        raise SystemExit("Put AB_NYC_2019.csv in data/ (Kaggle: dgomonov/new-york-city-airbnb-open-data)")
    return pd.read_csv(path)


def add_features(df):
    df = df.copy()
    name = df["name"].fillna("").str.lower()
    beds = name.str.extract(r"(\d+)\s*(?:br\b|bd\b|bdr|bed|bedroom)")[0].astype(float)
    df["bedrooms"] = beds.where(beds.between(1, 8))
    df.loc[name.str.contains("studio") & df["bedrooms"].isna(), "bedrooms"] = 0
    for k, pattern in KEYWORDS.items():
        df[k] = name.str.contains(pattern).astype(int)
    return df


def clean(df):
    """Returns the active short-stay listings and a log of every filter."""
    log = [("All listings", len(df))]

    def keep(frame, mask, why):
        frame = frame[mask]
        log.append((why, len(frame)))
        return frame

    df = keep(df, df["price"].between(20, 1000), "Price between $20 and $1,000 a night (drops $0 and $10,000 listings)")
    df = keep(df, df["minimum_nights"] <= 30, "Minimum stay of 30 nights or less (short stays only)")
    df = keep(df, df["availability_365"] > 0, "Open for at least one night in the coming year")
    recent = pd.to_datetime(df["last_review"]) >= SCRAPED - pd.Timedelta(days=365)
    df = keep(df, recent, "Reviewed in the 12 months before the data was collected (active)")
    return add_features(df).reset_index(drop=True), pd.DataFrame(log, columns=["step", "listings_left"])
