"""
Stage 3 — Feature Engineering.

Kaam: calendar + lag + rolling features banao.

*** Ek zaroori baat — lag boundary problem ***
Test set ke pehle 28 din ke lag_28 ke liye purana data chahiye jo TRAIN me hai.
Agar train aur test alag-alag features banaye, to test ke shuruaati rows ke
lags NaN ho jayenge. Isliye:
  1. train + test ko ek saath jodo (tag laga ke: kaunsa row kiska hai)
  2. combined data pe features banao (lags sirf PEECHE dekhte hain -> no leakage)
  3. wapas train/test me alag karo

Ye leakage nahi hai: lag/rolling sirf past values dekhte hain, koi statistic
test se train pe fit nahi hoti.

Input : data/interim/train.csv, data/interim/test.csv
Output: data/processed/train.csv, data/processed/test.csv
"""

import logging
import os

import pandas as pd
import yaml

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("feature_engineering")

TAG = "__set__"   # temporary column: "train" ya "test"


def load_params(path="params.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)["feature_engineering"]


def add_date_features(df):
    d = df["date"].dt
    df["dayofweek"] = d.dayofweek
    df["month"] = d.month
    df["year"] = d.year
    df["dayofmonth"] = d.day
    df["weekofyear"] = d.isocalendar().week.astype(int)
    df["is_weekend"] = (d.dayofweek >= 5).astype(int)
    return df


def add_lag_features(df, target, group_keys, lags):
    """Sales of the same (store, item) N days ago."""
    grouped = df.groupby(group_keys)[target]
    for lag in lags:
        df[f"lag_{lag}"] = grouped.shift(lag)
    return df


def add_rolling_features(df, target, group_keys, windows):
    """Rolling mean of PAST sales only.

    shift(1) PEHLE, rolling BAAD me -> aaj ka sale aaj ke feature me nahi jaata.
    Ye forecasting ki sabse common leakage galti hai.
    """
    grouped = df.groupby(group_keys)[target]
    for w in windows:
        df[f"rolling_mean_{w}"] = grouped.transform(
            lambda s: s.shift(1).rolling(w).mean()
        )
    return df


def main():
    params = load_params()
    target = params["target"]
    group_keys = params["group_keys"]

    # ---- 1) train + test jodo, tag laga ke ----
    train = pd.read_csv("data/interim/train.csv", parse_dates=["date"])
    test = pd.read_csv("data/interim/test.csv", parse_dates=["date"])
    train[TAG] = "train"
    test[TAG] = "test"

    combined = pd.concat([train, test], ignore_index=True)
    combined = combined.sort_values(group_keys + ["date"]).reset_index(drop=True)
    logger.info(f"combined train+test: {len(combined):,} rows")

    # ---- 2) features banao ----
    combined = add_date_features(combined)
    combined = add_lag_features(combined, target, group_keys, params["lags"])
    combined = add_rolling_features(combined, target, group_keys, params["rolling_windows"])

    # earliest rows ke lags NaN honge (koi history nahi) -> drop
    before = len(combined)
    combined = combined.dropna().reset_index(drop=True)
    logger.info(f"dropped {before - len(combined):,} warm-up rows (NaN lags)")

    # ---- 3) wapas alag karo ----
    train_out = combined[combined[TAG] == "train"].drop(columns=[TAG])
    test_out = combined[combined[TAG] == "test"].drop(columns=[TAG])
    logger.info(f"final train: {len(train_out):,} | test: {len(test_out):,}")

    os.makedirs("data/processed", exist_ok=True)
    train_out.to_csv("data/processed/train.csv", index=False)
    test_out.to_csv("data/processed/test.csv", index=False)
    logger.info("Saved -> data/processed/train.csv, data/processed/test.csv")


if __name__ == "__main__":
    main()