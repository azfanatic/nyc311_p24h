"""Pruebas de la referencia por tipo de queja. Ejecutar: python tests/test_baselines.py"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.baselines import CategoryRateClassifier  # noqa: E402


def _data():
    X = pd.DataFrame({"complaint_type": ["A"] * 100 + ["B"] * 100 + [None] * 10,
                      "borough": ["X"] * 210})
    y = np.array([1] * 90 + [0] * 10 + [0] * 80 + [1] * 20 + [1] * 5 + [0] * 5)
    return X, y


def test_rates_are_smoothed_and_ordered():
    X, y = _data()
    m = CategoryRateClassifier(smoothing=10).fit(X, y)
    prior = y.mean()
    assert abs(m.rates_["A"] - (90 + 10 * prior) / 110) < 1e-9
    assert m.rates_["A"] > 0.5 > m.rates_["B"]
    assert (m.predict(X.iloc[:100]) == 1).all() and (m.predict(X.iloc[100:200]) == 0).all()


def test_unseen_and_missing_use_global_rate():
    X, y = _data()
    m = CategoryRateClassifier().fit(X, y)
    new = pd.DataFrame({"complaint_type": ["NUEVA", None]})
    assert np.allclose(m.predict_proba(new)[:, 1][0], m.prior_)
    assert np.allclose(m.predict_proba(new).sum(axis=1), 1)


def test_only_uses_complaint_type():
    X, y = _data()
    m = CategoryRateClassifier().fit(X, y)
    X2 = X.copy()
    X2["borough"] = "OTRO"
    assert np.allclose(m.predict_proba(X), m.predict_proba(X2))


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
