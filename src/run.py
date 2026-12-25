"""Clean, price every listing out of fold, test mispricing against demand, draw the charts."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from model import errors, out_of_fold
from prepare import clean, load

ROOT = Path(__file__).resolve().parents[1]
BLUE, GREY, INK, ORANGE = "#257de0", "#9aa3ad", "#191919", "#f47230"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#cccccc"})


def main():
    raw = load()
    df, log = clean(raw)
    log.to_csv(ROOT / "results/cleaning_log.csv", index=False)
    oof = out_of_fold(df)
    df = df.join(oof)
    df["position"] = np.select([df["price"] < df["low"], df["price"] > df["high"]], ["Below range", "Above range"], "Within range")

    scores = {"Neighbourhood and room-type median": errors(df["price"], df["segment_median"]),
              "Gradient boosting": errors(df["price"], df["typical"])}
    coverage = float(100 * (df["position"] == "Within range").mean())

    # Demand: reviews per month, compared within the same borough and room type so location and type don't drive it
    df["demand_index"] = df["reviews_per_month"] / df.groupby(["neighbourhood_group", "room_type"])["reviews_per_month"].transform("median")
    demand = df.groupby("position").agg(listings=("id", "size"), median_reviews_per_month=("reviews_per_month", "median"),
                                        median_demand_index=("demand_index", "median"),
                                        median_price=("price", "median"), median_fair_price=("typical", "median")).round(2)
    demand = demand.loc[["Below range", "Within range", "Above range"]]
    demand.to_csv(ROOT / "results/pricing_vs_demand.csv")
    hosts = df.groupby(pd.cut(df["calculated_host_listings_count"], [0, 1, 9, 10_000], labels=["1 listing", "2-9", "10+"]),
                       observed=True).agg(listings=("id", "size"), median_price=("price", "median")).assign(
        share_pct=lambda t: (100 * t["listings"] / t["listings"].sum()).round(1))
    hosts.to_csv(ROOT / "results/host_size.csv")
    cols = ["id", "name", "neighbourhood_group", "neighbourhood", "room_type", "price", "typical", "low", "high", "position", "reviews_per_month"]
    df[cols].round(0).to_csv(ROOT / "results/listing_prices.csv", index=False)

    summary = {"listings_raw": len(raw), "listings_analysed": len(df), "hosts": int(df["host_id"].nunique()),
               "scores": scores, "range_coverage_pct": round(coverage, 1),
               "demand": demand.to_dict(orient="index"), "host_size": hosts.to_dict(orient="index"),
               "bedrooms_found_pct": round(float(100 * df["bedrooms"].notna().mean()), 1)}
    (ROOT / "results/summary.json").write_text(json.dumps(summary, indent=2, default=str))
    charts(df, demand)
    print(json.dumps(summary, indent=2, default=str))


def save(fig, name):
    fig.savefig(ROOT / "images" / name, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def charts(df, demand):
    # 1. Map of fair prices
    fig, ax = plt.subplots(figsize=(6.4, 6.4))
    ent = df[df["room_type"] == "Entire home/apt"].sort_values("typical")
    sc = ax.scatter(ent["longitude"], ent["latitude"], c=np.log10(ent["typical"]), s=3, cmap="Blues", vmin=np.log10(60), vmax=np.log10(400), linewidths=0)
    cb = fig.colorbar(sc, ax=ax, shrink=0.6, ticks=np.log10([75, 100, 150, 200, 300, 400]))
    cb.ax.set_yticklabels(["$75", "$100", "$150", "$200", "$300", "$400"])
    cb.set_label("Fair price per night", color="#666")
    ax.set_aspect(1 / np.cos(np.radians(40.7)))
    ax.axis("off")
    ax.set_title("Fair nightly price for an entire home, by location", loc="left", fontweight="bold")
    save(fig, "price_map.png")

    # 2. Demand by pricing position
    fig, ax = plt.subplots(figsize=(7.5, 2.8))
    d = demand["median_demand_index"].iloc[::-1]
    bars = ax.barh([f"{i} ({demand.loc[i, 'listings']:,.0f} listings)" for i in d.index], d.values, 0.55,
                   color=[ORANGE if "Above" in i else BLUE for i in d.index])
    ax.bar_label(bars, fmt="%.2f", padding=4)
    ax.axvline(1, color=GREY, lw=1, ls="--")
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ax.set_title("Listings priced above their range get a third fewer reviews", loc="left", fontweight="bold")
    ax.set_xlabel("Reviews per month, against the median for the same borough and room type (1.00)", color="#666")
    save(fig, "pricing_vs_demand.png")

    # 3. Predicted against actual
    fig, ax = plt.subplots(figsize=(5.2, 5))
    s = df.sample(6000, random_state=0)
    ax.scatter(s["typical"], s["price"], s=4, alpha=0.25, color=BLUE, linewidths=0)
    ax.plot([20, 1000], [20, 1000], color=INK, lw=1)
    ax.set(xscale="log", yscale="log", xlim=(20, 1000), ylim=(20, 1000), xlabel="Fair price from the model", ylabel="Listed price")
    ticks = [25, 50, 100, 250, 500, 1000]
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(matplotlib.ticker.FixedLocator(ticks))
        axis.set_major_formatter(matplotlib.ticker.FixedFormatter([f"${t:,}" for t in ticks]))
        axis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_title("Listed prices scatter widely around fair value", loc="left", fontweight="bold")
    save(fig, "predicted_vs_actual.png")


if __name__ == "__main__":
    main()
