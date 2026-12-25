"""Fair-price models: a typical price and an 80% range for each listing."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OrdinalEncoder

from prepare import CATEGORICAL, NUMERIC

FEATURES = NUMERIC + CATEGORICAL


def regressor(loss="squared_error", quantile=None):
    pre = ColumnTransformer([("num", "passthrough", NUMERIC),
                             ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CATEGORICAL)])
    kw = dict(loss=loss, learning_rate=0.05, max_iter=500, max_leaf_nodes=31, min_samples_leaf=40, l2_regularization=1.0,
              categorical_features=list(range(len(NUMERIC), len(FEATURES))), random_state=0)
    if quantile is not None:
        kw["quantile"] = quantile
    return make_pipeline(pre, HistGradientBoostingRegressor(**kw))


def fit_all(df):
    """Typical price (on the log scale), and the 10th and 90th percentile, all in dollars."""
    y = np.log(df["price"])
    return {"typical": regressor().fit(df[FEATURES], y),
            "low": regressor("quantile", 0.1).fit(df[FEATURES], y),
            "high": regressor("quantile", 0.9).fit(df[FEATURES], y)}


def predict(models, df):
    return pd.DataFrame({k: np.exp(m.predict(df[FEATURES])) for k, m in models.items()}, index=df.index)


def segment_median(train, test):
    keys = ["neighbourhood", "room_type"]
    med = train.groupby(keys)["price"].median().rename("p")
    fallback = train.groupby("room_type")["price"].median()
    p = test.join(med, on=keys)["p"]
    return p.fillna(test["room_type"].map(fallback))


def out_of_fold(df, folds=5):
    """Every listing priced by models that never saw it or any other listing from the same host."""
    out = pd.DataFrame(index=df.index, columns=["typical", "low", "high", "segment_median"], dtype=float)
    for tr, te in GroupKFold(folds).split(df, groups=df["host_id"]):
        a, b = df.iloc[tr], df.iloc[te]
        out.loc[b.index, ["typical", "low", "high"]] = predict(fit_all(a), b).to_numpy()
        out.loc[b.index, "segment_median"] = segment_median(a, b).to_numpy()
    return out


def errors(actual, predicted):
    pct = (predicted - actual).abs() / actual
    return {"median_abs_error_usd": round(float((predicted - actual).abs().median()), 1),
            "median_abs_error_pct": round(float(100 * pct.median()), 1),
            "within_25pct": round(float(100 * (pct <= 0.25).mean()), 1)}
