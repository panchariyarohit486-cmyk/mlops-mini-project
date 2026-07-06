"""
Experiment 1 — Baselines (self-contained, single file).

Dataset columns: date, store, item, sales
Target    : sales
Series key: (store, item)  -> one time series per store-item pair

Baselines:
  1. naive_lag7       -> sales of the same store-item 7 days ago
  2. moving_avg_28    -> mean of the previous 28 days of sales
  3. linreg_calendar  -> LinearRegression on calendar features only

Goal: establish the number every real model in exp2 must beat.
No ML tricks here on purpose. If exp2 can't beat these, the pipeline is broken.

Run from project root:
    python exp1_baseline.py
Then inspect runs:
    mlflow ui   ->  http://127.0.0.1:5000
"""

import dagshub
import mlflow
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

# ======================================================================
# CONFIG
# ======================================================================
DATA_PATH = "F:/mlops-mini-project/mlops-mini-project/data/external/train.csv"   # <-- apne CSV ka actual path yahan
VAL_MONTHS = 3

TARGET = "sales"
GROUP_KEYS = ["store", "item"]

CALENDAR_FEATURES = ["dayofweek", "month", "year", "dayofmonth", "weekofyear", "is_weekend"]

# exp2 / exp3 will train on exactly these columns:
FEATURE_COLS = (
    ["store", "item"]          # already numeric ids in this dataset
    + CALENDAR_FEATURES
    + [
        "lag_7", "lag_14", "lag_28",
        "rolling_mean_7", "rolling_mean_28",
    ]
)


# ======================================================================
# FEATURE ENGINEERING
# (exp2 / exp3 must use these exact same functions for fair comparison)
# ======================================================================
def load_data(path=DATA_PATH):
    """Load and sort by time within each series. Sorting matters:
    lag/rolling assume time order."""
    df = pd.read_csv(path, parse_dates=["date"])
    return df.sort_values(GROUP_KEYS + ["date"]).reset_index(drop=True)


def add_date_features(df):
    df = df.copy()
    df["dayofweek"] = df["date"].dt.dayofweek
    df["month"] = df["date"].dt.month
    df["year"] = df["date"].dt.year
    df["dayofmonth"] = df["date"].dt.day
    df["weekofyear"] = df["date"].dt.isocalendar().week.astype(int)
    df["is_weekend"] = (df["dayofweek"] >= 5).astype(int)
    return df


def add_history_features(df):
    """Lag + rolling features built from PAST values only.

    shift(1) comes BEFORE rolling -> today's sales can never leak into
    today's feature. This is the #1 leakage bug in forecasting projects.
    """
    df = df.copy()
    grouped = df.groupby(GROUP_KEYS)[TARGET]

    for lag in (7, 14, 28):
        df[f"lag_{lag}"] = grouped.shift(lag)

    for w in (7, 28):
        df[f"rolling_mean_{w}"] = grouped.transform(
            lambda s: s.shift(1).rolling(w).mean()
        )
    return df


def build_features(df):
    """Full pipeline: calendar + history, then drop warm-up rows."""
    df = add_date_features(df)
    df = add_history_features(df)
    # first ~28 days of each (store, item) have NaN lags -> drop them
    return df.dropna().reset_index(drop=True)


def time_split(df, val_months=VAL_MONTHS):
    """Chronological split. NEVER use a random split on time series."""
    cutoff = df["date"].max() - pd.DateOffset(months=val_months)
    train = df[df["date"] <= cutoff].copy()
    val = df[df["date"] > cutoff].copy()
    return train, val


# ======================================================================
# METRICS
# ======================================================================
def rmse(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mae(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return float(np.mean(np.abs(y_true - y_pred)))


def smape(y_true, y_pred):
    """Symmetric MAPE in %, ignoring points where both true & pred are 0."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    denom = (np.abs(y_true) + np.abs(y_pred)) / 2.0
    mask = denom != 0
    return float(np.mean(np.abs(y_true[mask] - y_pred[mask]) / denom[mask]) * 100)


def evaluate(y_true, y_pred):
    """All metrics in one dict -> plug straight into mlflow.log_metrics()."""
    return {
        "rmse": rmse(y_true, y_pred),
        "mae": mae(y_true, y_pred),
        "smape": smape(y_true, y_pred),
    }


# ======================================================================
# EXPERIMENT
# ======================================================================
def data_audit(raw):
    """Quick sanity report before modelling."""
    gap = raw.groupby(GROUP_KEYS)["date"].diff().dt.days.dropna().median()
    n_series = raw.groupby(GROUP_KEYS).ngroups
    print(f"rows: {len(raw):,} | series (store x item): {n_series}")
    print(f"date range: {raw['date'].min().date()} -> {raw['date'].max().date()}"
          f" | median gap between rows: {gap:.0f} day(s)")
    if gap != 1:
        print("NOTE: data is not daily -> 'lag_7' means 7 rows back, not 7 days.")
    print()


def log_run(run_name, y_true, y_pred, params, common):
    """One baseline = one MLflow run."""
    with mlflow.start_run(run_name=run_name):
        mlflow.log_params({**common, **params})
        scores = evaluate(y_true, y_pred)
        mlflow.log_metrics(scores)
        print(f"{run_name:<18} rmse={scores['rmse']:.4f}  "
              f"mae={scores['mae']:.4f}  smape={scores['smape']:.2f}%")
        return scores


def main():

    dagshub.init(repo_owner='panchariyarohit486', repo_name='mlops-mini-project', mlflow=True)
    mlflow.set_tracking_uri('https://dagshub.com/panchariyarohit486/mlops-mini-project.mlflow')
    mlflow.set_experiment("exp1_baseline")

    print("Loading data & building features...")
    raw = load_data()
    data_audit(raw)

    df = build_features(raw)
    train, val = time_split(df)

    print(f"train rows: {len(train):,} | val rows: {len(val):,}")
    print(f"val window : {val['date'].min().date()} -> {val['date'].max().date()}\n")

    y_val = val[TARGET]
    common = {
        "val_months": VAL_MONTHS,
        "n_train": len(train),
        "n_val": len(val),
    }

    results = {}

    # ---- 1) Seasonal naive: same weekday, last week ----
    results["naive_lag7"] = log_run(
        "naive_lag7", y_val, val["lag_7"],
        {"type": "naive", "lag": 7}, common,
    )

    # ---- 2) 28-day moving average (leakage-safe, shift happens in features) ----
    results["moving_avg_28"] = log_run(
        "moving_avg_28", y_val, val["rolling_mean_28"],
        {"type": "moving_average", "window": 28}, common,
    )

    # ---- 3) Linear regression on calendar features only ----
    feats = ["store", "item"] + CALENDAR_FEATURES
    model = LinearRegression()
    model.fit(train[feats], train[TARGET])
    preds = np.clip(model.predict(val[feats]), 0, None)  # sales >= 0
    results["linreg_calendar"] = log_run(
        "linreg_calendar", y_val, preds,
        {"type": "linear_regression", "features": "calendar_only"}, common,
    )

    best = min(results, key=lambda k: results[k]["rmse"])
    print(f"\nBest baseline: {best} (rmse={results[best]['rmse']:.4f})")
    print("=> Every exp2 model must beat this number.")


if __name__ == "__main__":
    main()