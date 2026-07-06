"""
Experiment 3 — Hyperparameter tuning (CatBoost + GridSearchCV).

exp2 me CatBoost best model tha -> ab uske hyperparameters GridSearchCV se tune.
Features / split / metrics / DagsHub tracking sab exp1_baseline se aate hain,
toh results exp1 baselines aur exp2 models se directly comparable rehte hain.

*** IMPORTANT — time series leakage ***
Normal GridSearchCV default me random KFold use karta hai -> future data past
folds me chala jata hai = leakage. Isliye cv=TimeSeriesSplit pass kiya hai,
jo har fold me sirf PAST se train aur FUTURE pe validate karta hai.

Flow:
  1. GridSearchCV (CatBoost + TimeSeriesSplit) -> best params
  2. Har grid combo ek nested MLflow run me log
  3. Best params se final model retrain (train + val) aur register

Run from project root:
    python exp3_tuning.py
Then inspect on DagsHub MLflow UI (experiment: exp3_hyperparam_tuning).
"""

import warnings

import dagshub
import mlflow
import numpy as np
from catboost import CatBoostRegressor
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit

from exp2_models import (
    DAGSHUB_REPO_NAME,
    DAGSHUB_REPO_OWNER,
    FEATURE_COLS,
    TARGET,
    TRACKING_URI,
    build_features,
    evaluate,
    load_data,
    time_split,
)

# ======================================================================
# CONFIG
# ======================================================================
SEED = 42
N_SPLITS = 3                        # TimeSeriesSplit folds
EXPERIMENT_NAME = "exp3_hyperparam_tuning"
REGISTERED_MODEL_NAME = "demand_forecaster_catboost"

# GridSearch chhota rakho -> combos = product of list lengths.
# Ye grid = 3 x 3 x 2 x 2 = 36 combos x 3 folds = 108 fits. Sambhaljao.
# Zyada params add karega to time exponentially badhega.
PARAM_GRID = {
    "iterations": [300, 600, 1000],
    "learning_rate": [0.03, 0.1, 0.2],
    "depth": [6, 8],
    "l2_leaf_reg": [3.0, 7.0],
}


def setup_tracking():
    dagshub.init(repo_owner=DAGSHUB_REPO_OWNER, repo_name=DAGSHUB_REPO_NAME, mlflow=True)
    mlflow.set_tracking_uri(TRACKING_URI)


def log_cv_trials(cv_results):
    """GridSearchCV ke har param combo ko ek nested MLflow run me log karo."""
    params_list = cv_results["params"]
    # sklearn RMSE ko negative karke rakhta hai (greater-is-better convention)
    mean_rmse = -cv_results["mean_test_score"]
    for params, score in zip(params_list, mean_rmse):
        with mlflow.start_run(nested=True):
            mlflow.log_params(params)
            mlflow.log_metric("cv_rmse", float(score))


# ======================================================================
# MAIN
# ======================================================================
def main():
    warnings.filterwarnings("ignore")

    setup_tracking()
    mlflow.set_experiment(EXPERIMENT_NAME)

    print("Loading data & building features (same pipeline as exp1/exp2)...")
    df = build_features(load_data())
    train, val = time_split(df)
    X_train, y_train = train[FEATURE_COLS], train[TARGET]
    X_val, y_val = val[FEATURE_COLS], val[TARGET]
    print(f"train: {X_train.shape} | val: {X_val.shape}")

    n_combos = int(np.prod([len(v) for v in PARAM_GRID.values()]))
    print(f"grid combos: {n_combos} x {N_SPLITS} folds = {n_combos * N_SPLITS} fits\n")

    with mlflow.start_run(run_name="catboost_gridsearch"):
        mlflow.log_params({
            "model": "catboost", "search": "grid_search_cv",
            "cv": f"TimeSeriesSplit({N_SPLITS})", "n_combos": n_combos, "seed": SEED,
        })

        base_model = CatBoostRegressor(
            random_seed=SEED, loss_function="RMSE", verbose=0,
        )

        # TimeSeriesSplit -> NO leakage. RMSE ke liye neg_root_mean_squared_error.
        grid = GridSearchCV(
            estimator=base_model,
            param_grid=PARAM_GRID,
            scoring="neg_root_mean_squared_error",
            cv=TimeSeriesSplit(n_splits=N_SPLITS),
            n_jobs=-1,
            verbose=1,
        )

        print("Running GridSearchCV (TimeSeriesSplit)...")
        grid.fit(X_train, y_train)

        # log every combo as a nested run
        log_cv_trials(grid.cv_results_)

        best = grid.best_params_
        best_cv_rmse = -grid.best_score_
        print(f"\nBest CV RMSE: {best_cv_rmse:.4f}")
        print("Best params:")
        for k, v in best.items():
            print(f"  {k}: {v}")

        mlflow.log_params({f"best_{k}": v for k, v in best.items()})
        mlflow.log_metric("best_cv_rmse", best_cv_rmse)

        # ---- final model: retrain on train + val, then register ----
        print("\nRetraining final model on train + val with best params...")
        X_full = np.vstack([X_train.values, X_val.values])
        y_full = np.concatenate([y_train.values, y_val.values])

        final_model = CatBoostRegressor(
            **best, random_seed=SEED, loss_function="RMSE", verbose=0,
        )
        final_model.fit(X_full, y_full, verbose=0)

        # val metrics -> exp1/exp2 se comparable number
        val_scores = evaluate(y_val, np.clip(final_model.predict(X_val), 0, None))
        mlflow.log_metrics({f"final_{k}": v for k, v in val_scores.items()})
        print(f"Final model val metrics: {val_scores}")

        mlflow.catboost.log_model(
            final_model, name="model",
            registered_model_name=REGISTERED_MODEL_NAME,
        )
        print(f"\nModel registered as '{REGISTERED_MODEL_NAME}'.")

        final_model.save_model("models/catboost_best.cbm")
        print("Saved local copy -> models/catboost_best.cbm")

    print("\nDone. exp1 baseline -> exp2 best -> exp3 tuned ka RMSE compare kar DagsHub UI me.")


if __name__ == "__main__":
    main()