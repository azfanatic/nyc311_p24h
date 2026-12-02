"""(Opcional) Versionamiento de experimentos y del modelo final con MLflow."""
from src.config import MLFLOW_EXPERIMENT_NAME, MLFLOW_TRACKING_URL
from src.evaluation import METRICS


def log_experiment(best, n_folds, final_name, final_params, final_metrics,
                   final_model, results_dir):
    import mlflow
    import mlflow.sklearn

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URL)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

    # Una corrida por modelo (mejor configuración), con métricas por corte
    for _, r in best.iterrows():
        with mlflow.start_run(run_name=r["modelo"]):
            mlflow.log_params({k.replace("model__", ""): str(v) for k, v in r["params"].items()})
            for m in METRICS:
                mlflow.log_metric(f"cv_{m}_mean", float(r[f"{m}_mean"]))
                mlflow.log_metric(f"cv_{m}_std", float(r[f"{m}_std"]))
                for k in range(1, n_folds + 1):
                    mlflow.log_metric(f"cv_{m}", float(r[f"fold{k}_{m}"]), step=k)

    # Corrida del modelo elegido: métricas en prueba, artefactos y modelo
    with mlflow.start_run(run_name=f"FINAL_{final_name}"):
        mlflow.log_params({k.replace("model__", ""): str(v) for k, v in final_params.items()})
        mlflow.log_metrics({f"test_{k}": float(v) for k, v in final_metrics.items()})
        mlflow.log_artifacts(str(results_dir))
        mlflow.sklearn.log_model(final_model, name="model")
