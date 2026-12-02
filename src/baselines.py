"""Referencia "solo tipo de queja": ¿cuánto se logra sin ninguna otra variable?"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin


class CategoryRateClassifier(ClassifierMixin, BaseEstimator):
    """Predice, para cada categoría de ``column``, la tasa de P_24h = 1 observada
    en el entrenamiento, suavizada hacia la tasa global:

        tasa = (positivos + smoothing * tasa_global) / (n + smoothing)

    Categorías no vistas (o vacías) reciben la tasa global. Es un "diccionario":
    sin pesos, sin interacciones, sin hora, sin día, sin borough.
    Trabaja sobre el DataFrame original (no usa el preprocesador).
    """

    def __init__(self, column: str = "complaint_type", smoothing: float = 10.0):
        self.column = column
        self.smoothing = smoothing

    def _keys(self, X) -> pd.Series:
        return X[self.column].astype(object).fillna("sin_dato")

    def fit(self, X, y):
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        if len(self.classes_) != 2:
            raise ValueError("Se requieren exactamente 2 clases.")
        pos = (y == self.classes_[1]).astype(float)
        self.prior_ = float(pos.mean())
        grp = (pd.DataFrame({"k": self._keys(X).to_numpy(), "y": pos})
               .groupby("k")["y"].agg(["sum", "count"]))
        rates = (grp["sum"] + self.smoothing * self.prior_) / (grp["count"] + self.smoothing)
        self.rates_ = rates.to_dict()
        return self

    def predict_proba(self, X):
        p1 = self._keys(X).map(self.rates_).astype(float).fillna(self.prior_).to_numpy()
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X):
        return self.classes_[(self.predict_proba(X)[:, 1] >= 0.5).astype(int)]
