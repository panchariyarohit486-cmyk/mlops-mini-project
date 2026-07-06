"""
Stage 4 — Model Building.

Kaam: exp3 ka best CatBoost model TRAIN data pe train karo aur save karo.
Params params.yaml -> model_building se aate hain (exp3 GridSearch ke winners).

Note: yahan sirf TRAIN pe fit karte hain. Test ko chhua nahi jaata -- woh
agle stage (evaluation) me use hoga. Isse test ek saaf held-out set rehta hai.

Input : data/processed/train.csv
Output: models/model.cbm
"""

import json
import logging
import os

import pandas as pd
import yaml
from catboost import CatBoostRegressor

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("model_building")

# non-feature columns (inputs nahi): date, aur target
NON_FEATURES = ["date"]


def load_params(path="params.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)["model_building"]


def get_feature_cols(df, target):
    """target aur date ko chhod ke baaki sab columns features hain."""
    return [c for c in df.columns if c not in NON_FEATURES + [target]]


def main():
    params = load_params()
    target = params["target"]

    train = pd.read_csv("data/processed/train.csv")
    feature_cols = get_feature_cols(train, target)
    X_train, y_train = train[feature_cols], train[target]
    logger.info(f"training on {X_train.shape[0]:,} rows, {X_train.shape[1]} features")
    logger.info(f"features: {feature_cols}")

    model = CatBoostRegressor(
        iterations=params["iterations"],
        learning_rate=params["learning_rate"],
        depth=params["depth"],
        l2_leaf_reg=params["l2_leaf_reg"],
        random_seed=params["random_seed"],
        loss_function="RMSE",
        verbose=0,
    )
    model.fit(X_train, y_train)
    logger.info("model trained")

    os.makedirs("models", exist_ok=True)
    model.save_model("models/model.cbm")

    # feature list bhi save karo -> evaluation same order use kare
    with open("models/feature_cols.json", "w") as f:
        json.dump(feature_cols, f)

    logger.info("Saved -> models/model.cbm, models/feature_cols.json")


if __name__ == "__main__":
    main()