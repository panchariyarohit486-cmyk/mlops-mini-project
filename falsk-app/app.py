"""
Demand Forecast — Flask prediction app (model from MLflow Registry).

Model ab local file se nahi, MLflow Model Registry (DagsHub) se load hota hai.
App hamesha registry ka `@<alias>` (default: staging) wala version uthata hai.
Registry me alias move karo -> app agli baar naya model use karega, code same.

Chalane ke liye:
    pip install flask catboost mlflow dagshub pandas
    set DAGSHUB_USER_TOKEN=<your_token>     (Windows: $env:DAGSHUB_USER_TOKEN=...)
    python app.py
    browser -> http://127.0.0.1:5000
"""

import json
import os

import pandas as pd
import yaml
from flask import Flask, render_template, request

app = Flask(__name__)

# ---- config: params.yaml ke mlflow section se, warna env / defaults ----
def load_mlflow_cfg(path="params.yaml"):
    """params.yaml mile to wahan se, warna environment variables se."""
    try:
        with open(path) as f:
            return yaml.safe_load(f)["mlflow"]
    except (FileNotFoundError, KeyError):
        return {
            "dagshub_repo_owner": os.environ.get("DAGSHUB_REPO_OWNER", "panchariyarohit486"),
            "dagshub_repo_name": os.environ.get("DAGSHUB_REPO_NAME", "mlops-mini-project"),
            "tracking_uri": os.environ.get("MLFLOW_TRACKING_URI",
                "https://dagshub.com/panchariyarohit486/mlops-mini-project.mlflow"),
            "registered_model_name": "demand_forecaster_catboost",
            "alias": "staging",
        }

CFG = load_mlflow_cfg()
FEATURES_PATH = "models/feature_cols.json"

model = None
feature_cols = None


def load_model():
    """MLflow Registry se model + feature order load karo (ek hi baar)."""
    global model, feature_cols
    import dagshub
    import mlflow

    dagshub.init(
        repo_owner=CFG["dagshub_repo_owner"],
        repo_name=CFG["dagshub_repo_name"],
        mlflow=True,
    )
    mlflow.set_tracking_uri(CFG["tracking_uri"])

    name = CFG["registered_model_name"]
    # DagsHub abhi @alias load reliably support nahi karta -> version se load.
    # params.yaml me model_version daal sakte ho (number ya 'latest').
    version = str(CFG.get("model_version", "1"))
    model_uri = f"models:/{name}/{version}"   # e.g. models:/demand_forecaster_catboost/1

    print(f"Loading model from registry: {model_uri}")
    model = mlflow.catboost.load_model(model_uri)
    print("Model loaded from registry.")

    # feature order: local json se (registry model isi order me trained tha)
    with open(FEATURES_PATH) as f:
        feature_cols = json.load(f)


def build_feature_row(form):
    """Form values -> single-row DataFrame in model's feature order.

    Calendar features date se derive; lag/rolling user se.
    """
    date = pd.to_datetime(form["date"])
    row = {
        "store": int(form["store"]),
        "item": int(form["item"]),
        "dayofweek": date.dayofweek,
        "month": date.month,
        "year": date.year,
        "dayofmonth": date.day,
        "weekofyear": int(date.isocalendar().week),
        "is_weekend": int(date.dayofweek >= 5),
        "lag_7": float(form["lag_7"]),
        "lag_14": float(form["lag_14"]),
        "lag_28": float(form["lag_28"]),
        "rolling_mean_7": float(form["rolling_mean_7"]),
        "rolling_mean_28": float(form["rolling_mean_28"]),
    }
    return pd.DataFrame([[row[c] for c in feature_cols]], columns=feature_cols)


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html", prediction=None)


@app.route("/predict", methods=["POST"])
def predict():
    try:
        X = build_feature_row(request.form)
        pred = float(model.predict(X)[0])
        pred = max(0, round(pred))
        return render_template("index.html", prediction=pred, form=request.form)
    except Exception as e:
        error = f"Prediction nahi ho paayi: {e}"
        return render_template("index.html", prediction=None, error=error,
                               form=request.form)


if __name__ == "__main__":
    # local dev: python app.py
    load_model()
    app.run(debug=True)
else:
    # production (gunicorn): model ko import time pe load karo, taaki
    # pehli request se pehle ready ho jaye
    load_model()