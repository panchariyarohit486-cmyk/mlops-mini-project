"""
Stage 4 — Model Building.

Kaam: exp3 ka best CatBoost model TRAIN data pe train karo, LOCAL save karo,
aur MLflow (DagsHub) pe bhi log karo. Registry stage ke liye run_id + model_uri
ek chhoti file `reports/run_info.json` me save ho jaate hain -- isse
model_registry.py automatically model dhoondh leta hai (koi manual ID nahi).

Note: yahan sirf TRAIN pe fit karte hain. Test agle stage me use hoga.

Input : data/processed/train.csv
Output: models/model.cbm, models/feature_cols.json, reports/run_info.json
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
        return yaml.safe_load(f)


def get_feature_cols(df, target):
    """target aur date ko chhod ke baaki sab columns features hain."""
    return [c for c in df.columns if c not in NON_FEATURES + [target]]


def log_to_mlflow(model, params, mlf_cfg):
    """Model + params ko DagsHub MLflow pe log karo, run_info.json save karo.

    Network / token na ho to crash mat karo -- local .cbm to bach hi gaya hai,
    DVC pipeline usi pe depend karta hai. Registry baad me chal jayega.
    """
    try:
        import dagshub
        import mlflow

        dagshub.init(
            repo_owner=mlf_cfg["dagshub_repo_owner"],
            repo_name=mlf_cfg["dagshub_repo_name"],
            mlflow=True,
        )
        mlflow.set_tracking_uri(mlf_cfg["tracking_uri"])
        mlflow.set_experiment(mlf_cfg["experiment_name"])

        with mlflow.start_run(run_name="catboost_final") as run:
            mlflow.log_params({
                "iterations": params["iterations"],
                "learning_rate": params["learning_rate"],
                "depth": params["depth"],
                "l2_leaf_reg": params["l2_leaf_reg"],
                "random_seed": params["random_seed"],
            })
            # artifact_path "model" -> model_uri = runs:/<run_id>/model
            mlflow.catboost.log_model(model, name="model")

            run_id = run.info.run_id
            model_uri = f"runs:/{run_id}/model"

        os.makedirs("reports", exist_ok=True)
        with open("reports/run_info.json", "w") as f:
            json.dump({"run_id": run_id, "model_uri": model_uri,
                       "artifact_path": "model"}, f, indent=2)

        logger.info(f"MLflow run logged: {run_id}")
        logger.info("Saved -> reports/run_info.json")

    except Exception as e:
        logger.warning(f"MLflow logging skipped ({type(e).__name__}: {e}). "
                       f"Local model saved, registry step abhi nahi chalega.")


def main():
    all_params = load_params()
    params = all_params["model_building"]
    mlf_cfg = all_params["mlflow"]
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

    # ---- local save (DVC output) ----
    os.makedirs("models", exist_ok=True)
    model.save_model("models/model.cbm")
    with open("models/feature_cols.json", "w") as f:
        json.dump(feature_cols, f)
    logger.info("Saved -> models/model.cbm, models/feature_cols.json")

    # ---- MLflow log + run_info.json (registry ke liye) ----
    log_to_mlflow(model, params, mlf_cfg)


if __name__ == "__main__":
    main()