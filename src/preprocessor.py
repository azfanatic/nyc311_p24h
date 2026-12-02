"""Preprocesamiento (imputación + escalado + codificación) dentro del pipeline.

Al vivir dentro del Pipeline, cada corte lo ajusta SOLO con su ventana de
entrenamiento; la validación/prueba únicamente se transforma.
"""
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import CAT_FEATURES, MIN_CATEGORY_FREQ, NUM_FEATURES


def build_preprocessor() -> ColumnTransformer:
    num = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="sin_dato")),
        # Categorías vistas < MIN_CATEGORY_FREQ veces en el entrenamiento (y las
        # nuevas que aparezcan en validación/prueba) caen en "infrecuente".
        ("encoder", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                  min_frequency=MIN_CATEGORY_FREQ,
                                  sparse_output=False)),
    ])
    return ColumnTransformer([("num", num, NUM_FEATURES), ("cat", cat, CAT_FEATURES)])
