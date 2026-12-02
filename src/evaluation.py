"""Búsqueda de hiperparámetros sobre cortes temporales, selección y prueba final."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             average_precision_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, make_scorer,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV

from src.config import PRIMARY_METRIC

# Métricas calculadas en cada corte. "precision/recall/f1" son de la clase 1
# (se cierra en < 24 h). La principal es PRIMARY_METRIC (roc_auc).
SCORING = {
    "roc_auc": "roc_auc",
    "average_precision": "average_precision",
    "f1_macro": "f1_macro",
    "balanced_accuracy": "balanced_accuracy",
    "accuracy": "accuracy",
    "precision": make_scorer(precision_score, zero_division=0),
    "recall": make_scorer(recall_score, zero_division=0),
    "f1": make_scorer(f1_score, zero_division=0),
}
METRICS = list(SCORING)


def params_to_str(params: dict) -> str:
    clean = {k.replace("model__", ""): v for k, v in params.items()}
    return json.dumps(clean, ensure_ascii=False, sort_keys=True) if clean else "(sin hiperparámetros)"


def run_search(name, spec, X_dev, y_dev, folds, n_jobs=1) -> pd.DataFrame:
    """Evalúa TODAS las configuraciones de la rejilla en los MISMOS cortes.

    El preprocesador va dentro del pipeline, así que en cada corte se ajusta
    únicamente con su ventana de entrenamiento. ``refit=False``: aquí solo se
    mide; el reajuste final se hace aparte con la ventana final.
    """
    cv = [(f.train_idx, f.val_idx) for f in folds]
    gs = GridSearchCV(spec.pipeline(), spec.grid or {}, scoring=SCORING, refit=False,
                      cv=cv, n_jobs=n_jobs, error_score=np.nan)
    gs.fit(X_dev, y_dev)
    res = gs.cv_results_

    rows = []
    for i, params in enumerate(res["params"]):
        row = {"modelo": name, "params": params, "config": params_to_str(params),
               "baseline": spec.is_baseline}
        for m in METRICS:
            row[f"{m}_mean"] = res[f"mean_test_{m}"][i]
            row[f"{m}_std"] = res[f"std_test_{m}"][i]
            for k in range(len(folds)):
                row[f"fold{k + 1}_{m}"] = res[f"split{k}_test_{m}"][i]
        rows.append(row)
    return pd.DataFrame(rows)


def best_per_model(results: pd.DataFrame) -> pd.DataFrame:
    """Mejor configuración de cada modelo: mayor media de la métrica principal
    (empate -> menor desviación entre cortes)."""
    pm, ps = f"{PRIMARY_METRIC}_mean", f"{PRIMARY_METRIC}_std"
    ordered = results.sort_values([pm, ps], ascending=[False, True], na_position="last")
    return ordered.groupby("modelo", sort=False).head(1).reset_index(drop=True)


def choose_model(best: pd.DataFrame) -> pd.Series:
    """Regla de selección declarada de antemano: el no-baseline con mayor ROC-AUC
    medio en los cortes de validación (el bloque de prueba NO interviene)."""
    candidates = best[~best["baseline"]]
    return candidates.iloc[0]  # best ya viene ordenado por métrica principal


def _scores(model, X):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def test_metrics(y_true, y_pred, y_score) -> dict:
    return {
        "roc_auc": roc_auc_score(y_true, y_score),
        "average_precision": average_precision_score(y_true, y_score),
        "f1_macro": f1_score(y_true, y_pred, average="macro"),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }


def fit_and_test(spec, params, X, y, final_fold):
    """Reajusta con la ventana final y evalúa UNA vez en el bloque de prueba."""
    model = clone(spec.pipeline()).set_params(**params)
    model.fit(X.iloc[final_fold.train_idx], y.iloc[final_fold.train_idx])
    X_te, y_te = X.iloc[final_fold.val_idx], y.iloc[final_fold.val_idx]
    y_pred = model.predict(X_te)
    metrics = test_metrics(y_te, y_pred, _scores(model, X_te))
    cm = confusion_matrix(y_te, y_pred, labels=[0, 1])
    return model, metrics, cm, y_te, y_pred


def plot_confusion(cm, title, path):
    labels = ["≥ 24 h (0)", "< 24 h (1)"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    ConfusionMatrixDisplay(cm, display_labels=labels).plot(ax=axes[0], colorbar=False, values_format="d")
    axes[0].set_title("Conteos")
    norm = cm / cm.sum(axis=1, keepdims=True)
    ConfusionMatrixDisplay(norm, display_labels=labels).plot(ax=axes[1], colorbar=False, values_format=".2f")
    axes[1].set_title("Normalizada por clase real")
    for ax in axes:
        ax.set_xlabel("Predicción")
        ax.set_ylabel("Real")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
