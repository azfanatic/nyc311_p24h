"""Pruebas de la validación temporal. Ejecutar:  python -m pytest -q  (o python tests/test_validation.py)"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.make_synthetic_data import make  # noqa: E402
from src.config import GAP_DAYS, N_SPLITS, TEST_DAYS, TRAIN_WINDOW_DAYS, VAL_DAYS  # noqa: E402
from src.target import make_target  # noqa: E402
from src.validation import check_labels_known, fold_table, make_temporal_split  # noqa: E402


def _df():
    return make_target(pd.DataFrame(make(6000, seed=1)["rows"]))


def test_target_definition():
    df = _df()
    assert set(df["P_24h"].unique()) == {0, 1}
    assert ((df["duration"] < pd.Timedelta(hours=24)) == (df["P_24h"] == 1)).all()
    assert (df["duration"] > pd.Timedelta(seconds=150)).all()


def test_test_block_is_last_days_and_untouched():
    df = _df()
    s = make_temporal_split(df)
    test = df.iloc[s.final.val_idx]
    assert test["created_date"].min() >= s.test_start
    assert (test["created_date"].dt.normalize().nunique()) == TEST_DAYS
    for f in s.folds:  # ningún corte (entrenamiento ni validación) toca la prueba
        assert df.iloc[f.val_idx]["created_date"].max() < s.test_start
        assert f.train_idx.max() < s.n_dev and f.val_idx.max() < s.n_dev


def test_folds_are_ordered_sliding_and_have_gap():
    df = _df()
    s = make_temporal_split(df)
    assert len(s.folds) == N_SPLITS >= 3
    for f in s.folds:
        tr, va = df.iloc[f.train_idx], df.iloc[f.val_idx]
        assert tr["created_date"].max() < va["created_date"].min()
        assert (f.val_start - f.train_end).days == GAP_DAYS + 1  # último día de train, hueco, 1er día de val
        assert (f.val_end - f.val_start).days + 1 == VAL_DAYS
        assert (f.train_end - f.train_start).days + 1 <= TRAIN_WINDOW_DAYS
        check_labels_known(df, f)  # asserts internos: etiquetas conocidas en el corte
    starts = [f.val_start for f in s.folds]
    assert starts == sorted(starts) and len(set(starts)) == len(starts)


def test_gap_is_needed_without_it_labels_would_be_unknown():
    df = _df()
    s = make_temporal_split(df)
    tab = fold_table(df, s)
    assert (tab["Sin etiqueta al corte (sin hueco)"] > 0).all()


def test_check_detects_leakage():
    df = _df()
    s = make_temporal_split(df)
    f = s.folds[0]
    bad = type(f)(f.name, np.append(f.train_idx, f.val_idx[0]), f.val_idx, f.train_start,
                  f.train_end, f.val_start, f.val_end)
    try:
        check_labels_known(df, bad)
    except AssertionError:
        return
    raise AssertionError("Debió detectar fuga de información")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
