"""Catálogo de modelos y rejillas de hiperparámetros.

Todos los candidatos comparten el mismo preprocesador y se evalúan con
EXACTAMENTE los mismos cortes temporales (ver evaluation.run_search).
"""
from dataclasses import dataclass, field

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from src.baselines import CategoryRateClassifier
from src.config import SEED
from src.preprocessor import build_preprocessor


@dataclass
class ModelSpec:
    estimator: object
    grid: dict = field(default_factory=dict)
    is_baseline: bool = False
    use_preprocessor: bool = True   # False: el estimador recibe el DataFrame tal cual

    def pipeline(self) -> Pipeline:
        steps = [("preprocessor", build_preprocessor())] if self.use_preprocessor else []
        return Pipeline(steps + [("model", self.estimator)])


def get_models(quick: bool = False) -> dict[str, ModelSpec]:
    """``quick=True`` reduce las rejillas (solo para probar que todo corre)."""
    if quick:
        lr_grid = {"model__C": [0.1, 1]}
        rf_grid = {"model__n_estimators": [100], "model__max_depth": [8, None],
                   "model__min_samples_leaf": [5]}
        svm_grid = {"model__C": [1], "model__gamma": ["scale"]}
        knn_grid = {"model__n_neighbors": [15, 31], "model__weights": ["uniform"]}
    else:
        lr_grid = {"model__C": [0.01, 0.1, 1, 10],
                   "model__class_weight": [None, "balanced"]}
        rf_grid = {"model__n_estimators": [200],
                   "model__max_depth": [8, 16, None],
                   "model__min_samples_leaf": [1, 5, 20]}
        svm_grid = {"model__C": [0.1, 1, 10], "model__gamma": ["scale", 0.01]}
        knn_grid = {"model__n_neighbors": [5, 15, 31, 61],
                    "model__weights": ["uniform", "distance"]}

    return {
        # --- Referencias (no usan las variables; fijan el piso a superar) ---
        "baseline_mayoritaria": ModelSpec(
            DummyClassifier(strategy="most_frequent"), is_baseline=True),
        "baseline_estratificada": ModelSpec(
            DummyClassifier(strategy="stratified", random_state=SEED), is_baseline=True),
        # Solo el tipo de queja: mide cuánto de la señal está en esa variable
        "baseline_tipo_queja": ModelSpec(
            CategoryRateClassifier(column="complaint_type", smoothing=10.0),
            is_baseline=True, use_preprocessor=False),
        # --- Modelos ---
        "regresion_logistica": ModelSpec(
            LogisticRegression(solver="lbfgs", max_iter=2000), lr_grid),
        "bosque_aleatorio": ModelSpec(
            RandomForestClassifier(random_state=SEED), rf_grid),
        "svm_rbf": ModelSpec(
            SVC(kernel="rbf", cache_size=500, random_state=SEED), svm_grid),
        "knn": ModelSpec(KNeighborsClassifier(), knn_grid),
    }
