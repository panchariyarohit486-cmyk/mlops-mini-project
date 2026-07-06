"""
Stage 2 — Data Preprocessing (cleaning).

Kaam: data ko saaf karo — dtypes theek karo, duplicates hatao, sort karo,
negative sales ko 0 pe clip karo. Yahan koi feature nahi banate (woh agla
stage hai), sirf raw data ko trustworthy banate hain.

Input : data/raw/train.csv, data/raw/test.csv
Output: data/interim/train.csv, data/interim/test.csv
"""

import logging
import os

import pandas as pd
import yaml

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("data_preprocessing")


def load_params(path="params.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)["data_preprocessing"]


def clean(df, group_keys, target, clip_negative):
    """Ek dataframe (train ya test) ko saaf karo."""
    before = len(df)

    df["date"] = pd.to_datetime(df["date"])
    df = df.drop_duplicates()
    df = df.sort_values(group_keys + ["date"]).reset_index(drop=True)

    # missing target wali rows kaam ki nahi
    df = df.dropna(subset=[target])

    if clip_negative:
        df[target] = df[target].clip(lower=0)

    logger.info(f"cleaned: {before:,} -> {len(df):,} rows "
                f"({before - len(df):,} removed)")
    return df


def main():
    params = load_params()

    os.makedirs("data/interim", exist_ok=True)
    for split in ["train", "test"]:
        df = pd.read_csv(f"data/raw/{split}.csv")
        df = clean(df, params["group_keys"], params["target"], params["clip_negative"])
        df.to_csv(f"data/interim/{split}.csv", index=False)
        logger.info(f"Saved -> data/interim/{split}.csv")


if __name__ == "__main__":
    main()