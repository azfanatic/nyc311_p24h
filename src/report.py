"""Tablas en Markdown y relleno automático del README (entre marcadores)."""
import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import PRIMARY_METRIC
from src.evaluation import METRICS


def df_to_md(df: pd.DataFrame, floatfmt: str = "{:.3f}") -> str:
    cols = list(df.columns)
    fmt = lambda v: floatfmt.format(v) if isinstance(v, (float, np.floating)) else str(v)
    lines = ["| " + " | ".join(map(str, cols)) + " |",
             "|" + "|".join("---" for _ in cols) + "|"]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(fmt(v) for v in row) + " |")
    return "\n".join(lines)


def pm(mean, std) -> str:
    return f"{mean:.3f} ± {std:.3f}"


def model_comparison_table(best: pd.DataFrame, n_folds: int) -> pd.DataFrame:
    """Mejor configuración de cada modelo: métrica principal por corte + otras medias."""
    rows = []
    for _, r in best.iterrows():
        row = {"Modelo": r["modelo"], "Configuración": f"`{r['config']}`"}
        for k in range(1, n_folds + 1):
            row[f"{PRIMARY_METRIC} corte {k}"] = r[f"fold{k}_{PRIMARY_METRIC}"]
        row[f"{PRIMARY_METRIC} media ± std"] = pm(r[f"{PRIMARY_METRIC}_mean"], r[f"{PRIMARY_METRIC}_std"])
        for m in ["f1_macro", "balanced_accuracy", "precision", "recall", "accuracy"]:
            row[f"{m} (media)"] = r[f"{m}_mean"]
        rows.append(row)
    return pd.DataFrame(rows)


def chosen_per_fold_table(chosen: pd.Series, n_folds: int) -> pd.DataFrame:
    rows = []
    for m in METRICS:
        row = {"Métrica": m}
        for k in range(1, n_folds + 1):
            row[f"Corte {k}"] = chosen[f"fold{k}_{m}"]
        row["Media"] = chosen[f"{m}_mean"]
        row["Std"] = chosen[f"{m}_std"]
        rows.append(row)
    return pd.DataFrame(rows)


def final_tables(name, config, metrics, cm, n_test, pos_rate, baseline_metrics=None) -> str:
    tn, fp, fn, tp = cm.ravel()
    met = {"Métrica": list(metrics), name: list(metrics.values())}
    if baseline_metrics:
        met["baseline_mayoritaria"] = [baseline_metrics[k] for k in metrics]
    cm_df = pd.DataFrame(
        {"Predicho ≥ 24 h (0)": [f"TN = {tn}", f"FN = {fn}"],
         "Predicho < 24 h (1)": [f"FP = {fp}", f"TP = {tp}"]},
        index=["**Real ≥ 24 h (0)**", "**Real < 24 h (1)**"]).reset_index(names="")
    return (f"**Modelo elegido:** `{name}` con `{config}`  \n"
            f"**Bloque de prueba:** {n_test:,} solicitudes ({100 * pos_rate:.1f}% con P_24h = 1)\n\n"
            + df_to_md(pd.DataFrame(met)) + "\n\n**Matriz de confusión** "
            "(clase positiva = se cierra en < 24 h):\n\n" + df_to_md(cm_df))


def fill_readme(readme: Path, sections: dict[str, str]) -> None:
    """Reemplaza el contenido entre <!-- BEGIN:x --> y <!-- END:x -->."""
    text = readme.read_text(encoding="utf-8")
    for key, content in sections.items():
        pattern = re.compile(rf"(<!-- BEGIN:{key} -->)(.*?)(<!-- END:{key} -->)", re.S)
        if not pattern.search(text):
            print(f"[aviso] marcador {key} no existe en {readme.name}")
            continue
        text = pattern.sub(lambda m: f"{m.group(1)}\n{content}\n{m.group(3)}", text)
    readme.write_text(text, encoding="utf-8")
