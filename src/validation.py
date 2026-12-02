"""Validación temporal con ventana deslizante y verificación de etiquetas.

Diseño (todo en DÍAS calendario, sobre solicitudes ordenadas por created_date):

    |<-------------- desarrollo (dev) -------------->|<--- prueba final --->|
    |  cortes 1..k (entrenar / hueco / validar)       |  TEST_DAYS últimos   |

* El bloque de prueba son los últimos ``TEST_DAYS`` días y NO se toca hasta el final.
* Con los días anteriores se usa ``sklearn.model_selection.TimeSeriesSplit``
  sobre el eje de DÍAS (``test_size`` = VAL_DAYS, ``gap`` = GAP_DAYS,
  ``max_train_size`` = TRAIN_WINDOW_DAYS => ventana deslizante), y luego los
  índices de día se convierten en índices de fila. Así los cortes caen en
  fronteras de día y el hueco se mide en tiempo, no en número de filas.
* HUECO: la etiqueta de una solicitud creada en ``t`` solo se conoce en
  ``min(closed_date, t + 24 h)``. Si el entrenamiento terminara pegado al corte,
  las solicitudes de las últimas 24 h aún no tendrían etiqueta (o solo se
  conocerían las que cerraron rápido, sesgando P_24h hacia 1). El hueco de
  >= 24 h evita ambas cosas.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

from src.config import (GAP_DAYS, HORIZON_HOURS, N_SPLITS, TARGET, TEST_DAYS,
                        TRAIN_WINDOW_DAYS, VAL_DAYS)


@dataclass(frozen=True)
class Fold:
    name: str
    train_idx: np.ndarray      # posiciones (filas) de entrenamiento
    val_idx: np.ndarray        # posiciones de validación (o de prueba en "final")
    train_start: pd.Timestamp  # primer día de entrenamiento (00:00)
    train_end: pd.Timestamp    # último día de entrenamiento (00:00 de ese día)
    val_start: pd.Timestamp    # primer día evaluado (00:00) = instante del corte
    val_end: pd.Timestamp      # último día evaluado (00:00 de ese día)

    @property
    def cut(self) -> pd.Timestamp:
        """Instante en que se "congela" el conocimiento: inicio de la validación."""
        return self.val_start


@dataclass(frozen=True)
class TemporalSplit:
    folds: list            # cortes de validación (sobre el bloque dev)
    final: Fold            # entrenamiento final -> prueba
    test_start: pd.Timestamp
    n_dev: int             # filas del bloque de desarrollo (primeras n_dev filas)


def make_temporal_split(df: pd.DataFrame) -> TemporalSplit:
    """``df`` debe estar ordenado por created_date (lo hace make_target)."""
    if GAP_DAYS * 24 < HORIZON_HOURS:
        raise ValueError("GAP_DAYS debe cubrir el horizonte de 24 h del target.")
    if not df["created_date"].is_monotonic_increasing:
        raise ValueError("El DataFrame debe estar ordenado por created_date.")

    day = df["created_date"].dt.normalize()
    first_day, last_day = day.min(), day.max()
    test_start = last_day - pd.Timedelta(days=TEST_DAYS - 1)
    n_dev_days = (test_start - first_day).days
    day_idx = (day - first_day).dt.days.to_numpy()

    needed = N_SPLITS * VAL_DAYS + GAP_DAYS + 1
    if n_dev_days < needed:
        raise ValueError(f"Solo hay {n_dev_days} días de desarrollo; se necesitan >= {needed}.")

    def to_ts(d):  # índice de día -> Timestamp
        return first_day + pd.Timedelta(days=int(d))

    tscv = TimeSeriesSplit(n_splits=N_SPLITS, test_size=VAL_DAYS, gap=GAP_DAYS,
                           max_train_size=TRAIN_WINDOW_DAYS)
    folds = []
    for k, (tr_days, va_days) in enumerate(tscv.split(np.arange(n_dev_days)), start=1):
        folds.append(Fold(
            name=f"Corte {k}",
            train_idx=np.flatnonzero(np.isin(day_idx, tr_days)),
            val_idx=np.flatnonzero(np.isin(day_idx, va_days)),
            train_start=to_ts(tr_days[0]), train_end=to_ts(tr_days[-1]),
            val_start=to_ts(va_days[0]), val_end=to_ts(va_days[-1]),
        ))

    # Entrenamiento final: misma ventana deslizante (y mismo hueco) que en los cortes
    tr_days = np.arange(n_dev_days - GAP_DAYS - TRAIN_WINDOW_DAYS, n_dev_days - GAP_DAYS)
    tr_days = tr_days[tr_days >= 0]
    final = Fold(
        name="Final (prueba)",
        train_idx=np.flatnonzero(np.isin(day_idx, tr_days)),
        val_idx=np.flatnonzero(day_idx >= n_dev_days),
        train_start=to_ts(tr_days[0]), train_end=to_ts(tr_days[-1]),
        val_start=test_start, val_end=last_day,
    )
    n_dev = int((day_idx < n_dev_days).sum())
    return TemporalSplit(folds=folds, final=final, test_start=test_start, n_dev=n_dev)


def check_labels_known(df: pd.DataFrame, fold: Fold) -> dict:
    """Verifica (con asserts) que NINGUNA etiqueta de entrenamiento es del futuro.

    Para cada fila de entrenamiento: ``label_known_at <= cut``.
    Devuelve además cuántas solicitudes habrían tenido la etiqueta aún
    desconocida en el corte si NO se dejara el hueco (justificación del hueco).
    """
    cut = fold.cut
    horizon = pd.Timedelta(hours=HORIZON_HOURS)
    train, val = df.iloc[fold.train_idx], df.iloc[fold.val_idx]

    assert len(np.intersect1d(fold.train_idx, fold.val_idx)) == 0, "Filas repetidas"
    assert train["created_date"].max() < cut, "Entrenamiento no es anterior al corte"
    assert val["created_date"].min() >= cut, "Validación empieza antes del corte"
    assert train["label_known_at"].max() <= cut, \
        f"{fold.name}: hay etiquetas de entrenamiento que aún no se conocían en el corte"
    assert (train["created_date"] + horizon <= cut).all(), \
        f"{fold.name}: entrenamiento no respeta el hueco de {HORIZON_HOURS} h"

    gap_rows = df[(df["created_date"] >= cut - horizon) & (df["created_date"] < cut)]
    return {
        "max_label_known_at": train["label_known_at"].max(),
        "filas_en_hueco": int(len(gap_rows)),
        "sin_etiqueta_en_corte_si_no_hubiera_hueco": int((gap_rows["label_known_at"] > cut).sum()),
    }


def fold_table(df: pd.DataFrame, split: TemporalSplit) -> pd.DataFrame:
    """Tabla con fechas y tamaños de cada corte + bloque de prueba final."""
    rows = []
    for fold in [*split.folds, split.final]:
        info = check_labels_known(df, fold)
        tr, va = df.iloc[fold.train_idx], df.iloc[fold.val_idx]
        d = lambda t: t.strftime("%Y-%m-%d")
        rows.append({
            "Corte": fold.name,
            "Entrenamiento": f"{d(fold.train_start)} → {d(fold.train_end)}",
            "n_train": len(tr),
            "%P24h train": f"{100 * tr[TARGET].mean():.1f}",
            "Hueco": d(fold.train_end + pd.Timedelta(days=1))
                     if GAP_DAYS == 1 else f"{GAP_DAYS} días",
            "Evaluación": f"{d(fold.val_start)} → {d(fold.val_end)}",
            "n_eval": len(va),
            "%P24h eval": f"{100 * va[TARGET].mean():.1f}",
            "Filas en hueco": info["filas_en_hueco"],
            "Sin etiqueta al corte (sin hueco)": info["sin_etiqueta_en_corte_si_no_hubiera_hueco"],
        })
    return pd.DataFrame(rows)
