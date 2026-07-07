"""
Model Registry — best model ko MLflow Model Registry (DagsHub) me register karo.

run_id aur model_uri APNE AAP `reports/run_info.json` se aate hain (jo
model_building ne save ki thi). Tujhe kuch manually daalne ki zaroorat nahi.

Ye stage DVC pipeline ka hissa NAHI hai (registration ek soch-samajh ke liya
gaya decision hota hai, har repro pe nahi). Ise alag se chalao:
    python src/models/model_registry.py

Pehle model_building chal chuka hona chahiye (taaki run_info.json bane).
"""

import json
import logging

import yaml

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("model_registry")


def load_params(path="params.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)["mlflow"]


def load_run_info(path="reports/run_info.json"):
    try:
        with open(path) as f:
            return json.load(f)
    except FileNotFoundError:
        raise FileNotFoundError(
            f"{path} nahi mili. Pehle model_building chalao "
            f"(woh MLflow pe log karke ye file banata hai)."
        )


def main():
    import dagshub
    import mlflow
    from mlflow.tracking import MlflowClient

    cfg = load_params()
    info = load_run_info()

    run_id = info["run_id"]
    model_uri = info["model_uri"]        # runs:/<run_id>/model
    model_name = cfg["registered_model_name"]
    alias = cfg.get("alias", "staging")

    logger.info(f"Registering from run_id={run_id}")
    logger.info(f"model_uri={model_uri}")

    # ---- tracking setup (same DagsHub repo) ----
    dagshub.init(
        repo_owner=cfg["dagshub_repo_owner"],
        repo_name=cfg["dagshub_repo_name"],
        mlflow=True,
    )
    mlflow.set_tracking_uri(cfg["tracking_uri"])

    # ---- (optional) test metrics ko usi run me log kar do, taaki registry
    # entry ke saath performance bhi dikhe ----
    try:
        with open("reports/metrics.json") as f:
            metrics = json.load(f)
        with mlflow.start_run(run_id=run_id):
            mlflow.log_metrics({k: v for k, v in metrics.items()
                                if isinstance(v, (int, float))})
        logger.info(f"Logged test metrics to run: {metrics}")
    except FileNotFoundError:
        logger.info("metrics.json nahi mili -> metrics log skip (koi baat nahi).")

    # ---- register ----
    result = mlflow.register_model(model_uri=model_uri, name=model_name)
    version = result.version
    logger.info(f"Registered '{model_name}' as version {version}")

    # ---- version ko ek alias do (e.g. 'staging' / 'champion') ----
    # Alias modern MLflow ka tarika hai. Purane stages (Staging/Production)
    # deprecated ho gaye, isliye alias use kar rahe hain.
    client = MlflowClient()
    try:
        client.set_registered_model_alias(model_name, alias, version)
        logger.info(f"Alias '@{alias}' -> version {version} set kar diya")
    except Exception as e:
        logger.warning(f"Alias set nahi hua ({type(e).__name__}: {e}). "
                       f"Version phir bhi register ho gaya hai.")

    print(f"\nDONE: '{model_name}' v{version} registered "
          f"(alias: @{alias}).")
    print("DagsHub -> Models section me dekh sakte ho.")


if __name__ == "__main__":
    main()