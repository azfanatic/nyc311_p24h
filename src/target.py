"""Construcción del target P_24h y de las variables disponibles al registrar."""
import numpy as np
import pandas as pd

from src.config import CAT_FEATURES, HORIZON_HOURS, MIN_DURATION_SECONDS, TARGET


def make_target(df: pd.DataFrame) -> pd.DataFrame:
    """Devuelve el DataFrame con:

    * ``P_24h``: 1 si la solicitud se cerró en < 24 h, 0 si tardó >= 24 h
      (equivale a ``Diff.dt.days > 0 -> 0`` de la clase).
    * ``label_known_at``: instante en que la etiqueta ya es conocible.
        - Si cerró en < 24 h (P=1): se conoce en ``closed_date``.
        - Si no (P=0): se conoce en ``created_date + 24 h`` (ahí sigue abierta).
      Es la base para verificar que no hay fuga de información (ver validation.py).
    * Features que existen al registrar: hora (seno/coseno) y día de la semana.

    No modifica el DataFrame de entrada.
    """
    horizon = pd.Timedelta(hours=HORIZON_HOURS)
    out = df.copy()
    out["created_date"] = pd.to_datetime(out["created_date"])
    out["closed_date"] = pd.to_datetime(out["closed_date"])

    # Duración y filtro de la clase (descarta abiertas -NaT- y cierres <= 150 s)
    out["duration"] = out["closed_date"] - out["created_date"]
    out = out[out["duration"] > pd.Timedelta(seconds=MIN_DURATION_SECONDS)].copy()

    out[TARGET] = (out["duration"] < horizon).astype(int)
    deadline = out["created_date"] + horizon
    out["label_known_at"] = pd.concat([out["closed_date"], deadline], axis=1).min(axis=1)

    # Variables disponibles al registrar la solicitud
    hour = out["created_date"].dt.hour + out["created_date"].dt.minute / 60
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    out["weekday"] = out["created_date"].dt.day_name()

    # object evita diferencias de dtype 'str' (pandas 3) con los imputadores
    for col in CAT_FEATURES:
        out[col] = out[col].astype(object)

    return out.sort_values(["created_date", "unique_key"]).reset_index(drop=True)


def target_report(raw: pd.DataFrame, df: pd.DataFrame) -> dict:
    """Resumen de qué se filtró y cómo quedó el target."""
    closed = pd.to_datetime(raw["closed_date"])
    created = pd.to_datetime(raw["created_date"])
    dur = closed - created
    return {
        "filas_descargadas": int(len(raw)),
        "sin_closed_date": int(closed.isna().sum()),
        "duracion_<=_150s_o_negativa": int((dur <= pd.Timedelta(seconds=MIN_DURATION_SECONDS)).sum()),
        "filas_usadas": int(len(df)),
        "primera_solicitud": str(df["created_date"].min()),
        "ultima_solicitud": str(df["created_date"].max()),
        "proporcion_P_24h_1": round(float(df[TARGET].mean()), 4),
    }
