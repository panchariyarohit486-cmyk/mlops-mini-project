"""
Experiment 2 — Model comparison: 10 models, same features, same split.

Features, split aur metrics sab exp1_baseline.py se import hote hain,
isliye results baselines ke saath directly comparable hain.
(Dono files same folder me honi chahiye.)

Models (10):
  linear_regression, ridge, lasso, decision_tree, random_forest,
  extra_trees, hist_gradient_boosting, xgboost, lightgbm, catboost

Run from project root:
    python exp2_models.py
Then inspect runs:
    mlflow ui  ->  http://127.0.0.1:5000   (experiment: exp2_model_comparison)
"""

import time
import warnings

import dagshub
import mlflow
import numpy as np
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor

from exp_base_line import (
    FEATURE_COLS,
    TARGET,
    build_features,
    evaluate,
    load_data,
    time_split,
)

SEED = 42
# Metrics-only by default. Real data pe 10 models save karne se MemoryError
# aata hai (bade trees) aur skops serialization bhi fail hoti hai.
# Sirf ek final best model exp3 me save karenge. True karna ho to cloudpickle
# format use hota hai (neeche log_model call me) -> skops wala crash nahi hoga.
LOG_MODELS = False

# DagsHub remote tracking. Local mlflow ui ke bajaye runs yahan jayenge.
# NOTE: private repo ke liye DAGSHUB_USER_TOKEN env var set karna padta hai.
DAGSHUB_REPO_OWNER = "panchariyarohit486"
DAGSHUB_REPO_NAME = "mlops-mini-project"
TRACKING_URI = f"https://dagshub.com/{DAGSHUB_REPO_OWNER}/{DAGSHUB_REPO_NAME}.mlflow"


def setup_tracking():
    dagshub.init(repo_owner=DAGSHUB_REPO_OWNER, repo_name=DAGSHUB_REPO_NAME, mlflow=True)
    mlflow.set_tracking_uri(TRACKING_URI)


# ======================================================================
# MODELS
# ======================================================================
def build_models():
    """10 models, default-ish params (tuning exp3 ka kaam hai).

    XGBoost / LightGBM / CatBoost installed na ho toh skip + warning,
    taaki script crash na ho.
    """
    models = {
        "linear_regression": LinearRegression(),
        "ridge": Ridge(random_state=SEED),
        "lasso": Lasso(random_state=SEED, max_iter=10_000),
        "decision_tree": DecisionTreeRegressor(random_state=SEED),
        "random_forest": RandomForestRegressor(random_state=SEED, n_jobs=-1),
        "extra_trees": ExtraTreesRegressor(random_state=SEED, n_jobs=-1),
        "hist_gradient_boosting": HistGradientBoostingRegressor(random_state=SEED),
    }

    try:
        from xgboost import XGBRegressor
        models["xgboost"] = XGBRegressor(random_state=SEED, n_jobs=-1, verbosity=0)
    except ImportError:
        print("!! xgboost missing -> pip install xgboost")

    try:
        from lightgbm import LGBMRegressor
        models["lightgbm"] = LGBMRegressor(random_state=SEED, n_jobs=-1, verbose=-1)
    except ImportError:
        print("!! lightgbm missing -> pip install lightgbm")

    try:
        from catboost import CatBoostRegressor
        models["catboost"] = CatBoostRegressor(random_seed=SEED, verbose=0)
    except ImportError:
        print("!! catboost missing -> pip install catboost")

    return models


def loggable_params(model):
    """Sirf simple-type params log karo -> MLflow UI clean rehta hai."""
    return {
        k: v
        for k, v in model.get_params().items()
        if isinstance(v, (int, float, str, bool)) or v is None
    }


# ======================================================================
# EXPERIMENT
# ======================================================================
def main():
    warnings.filterwarnings("ignore")
    setup_tracking()
    mlflow.set_experiment("exp2_model_comparison")

    print("Loading data & building features (same pipeline as exp1)...")
    df = build_features(load_data())
    train, val = time_split(df)
    X_train, y_train = train[FEATURE_COLS], train[TARGET]
    X_val, y_val = val[FEATURE_COLS], val[TARGET]
    print(f"train: {X_train.shape} | val: {X_val.shape}\n")

    models = build_models()
    print(f"\nRunning {len(models)} models...\n")

    results = []
    for name, model in models.items():
        with mlflow.start_run(run_name=name):
            t0 = time.time()
            model.fit(X_train, y_train)
            train_time = time.time() - t0

            preds = np.clip(model.predict(X_val), 0, None)  # demand >= 0
            scores = evaluate(y_val, preds)

            mlflow.log_params({"model": name, "seed": SEED,
                               "n_features": len(FEATURE_COLS),
                               **loggable_params(model)})
            mlflow.log_metrics({**scores, "train_time_sec": round(train_time, 2)})
            if LOG_MODELS:
                # cloudpickle avoids the skops serialization errors;
                # name= avoids the artifact_path deprecation warning.
                mlflow.sklearn.log_model(
                    model, name="model", serialization_format="cloudpickle"
                )

            results.append((name, scores["rmse"], scores["mae"],
                            scores["smape"], train_time))
            print(f"{name:<24} rmse={scores['rmse']:.4f}  mae={scores['mae']:.4f}  "
                  f"smape={scores['smape']:.2f}%  ({train_time:.1f}s)")

    # ---- leaderboard ----
    results.sort(key=lambda r: r[1])
    print("\n" + "=" * 68)
    print("LEADERBOARD (sorted by RMSE)")
    print("=" * 68)
    print(f"{'#':<3}{'model':<26}{'rmse':>10}{'mae':>10}{'smape%':>9}{'time_s':>8}")
    for i, (name, r, m, s, t) in enumerate(results, 1):
        print(f"{i:<3}{name:<26}{r:>10.4f}{m:>10.4f}{s:>9.2f}{t:>8.1f}")

    best = results[0]
    print(f"\nBest model: {best[0]} (rmse={best[1]:.4f})")
    print("=> exp1 baselines se compare kar MLflow UI me, aur exp3 me isi model ko tune karenge.")


if __name__ == "__main__":
    main()