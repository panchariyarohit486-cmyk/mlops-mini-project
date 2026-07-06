"""
Stage 5 — Model Evaluation.

Kaam: saved model ko TEST data pe check karo aur metrics save karo.
DVC in metrics ko track karta hai, to `dvc metrics show` se experiments
compare kar sakte ho.

Input : models/model.cbm, models/feature_cols.json, data/processed/test.csv
Output: reports/metrics.json
"""

import json
import logging
import os

import numpy as np
import pandas as pd
import yaml
from catboost import CatBoostRegressor

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("model_evaluation")


def load_params(path="params.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)["model_evaluation"]


# ---- metrics (exp1/exp2/exp3 wale hi, taaki numbers comparable rahein) ----
def rmse(y, p):
    return float(np.sqrt(np.mean((np.asarray(y, float) - np.asarray(p, float)) ** 2)))


def mae(y, p):
    return float(np.mean(np.abs(np.asarray(y, float) - np.asarray(p, float))))


def smape(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    denom = (np.abs(y) + np.abs(p)) / 2.0
    mask = denom != 0
    return float(np.mean(np.abs(y[mask] - p[mask]) / denom[mask]) * 100)


def main():
    params = load_params()
    target = params["target"]

    # feature order model_building wala hi
    with open("models/feature_cols.json") as f:
        feature_cols = json.load(f)

    test = pd.read_csv("data/processed/test.csv")
    X_test, y_test = test[feature_cols], test[target]

    model = CatBoostRegressor()
    model.load_model("models/model.cbm")

    preds = np.clip(model.predict(X_test), 0, None)  # demand >= 0

    metrics = {
        "rmse": rmse(y_test, preds),
        "mae": mae(y_test, preds),
        "smape": smape(y_test, preds),
        "n_test": int(len(y_test)),
    }
    logger.info(f"TEST metrics: {metrics}")

    os.makedirs("reports", exist_ok=True)
    with open("reports/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    logger.info("Saved -> reports/metrics.json")


if __name__ == "__main__":
    main()