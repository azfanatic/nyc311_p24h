"""Punto de entrada: python train.py

Flujo:
 1. Carga datos (API o caché) y construye P_24h.
 2. Reserva el último bloque de días (prueba) y arma los cortes temporales.
 3. Verifica que las etiquetas de entrenamiento se conocían en cada corte.
 4. Evalúa baselines + 4 modelos con sus rejillas, en los MISMOS cortes.
 5. Elige modelo por la métrica principal (solo con validación).
 6. Evalúa el modelo elegido UNA vez en el bloque de prueba.
"""
import argparse
import json
import sys
import warnings
from pathlib import Path

import pandas as pd
from sklearn.model_selection import ParameterGrid

from src.config import PRIMARY_METRIC, RESULTS_DIR, ROOT, TARGET
from src.evaluation import (best_per_model, choose_model, fit_and_test,
                            params_to_str, plot_confusion, run_search)
from src.io import Dataset
from src.models import get_models
from src.report import (chosen_per_fold_table, df_to_md, fill_readme,
                        final_tables, model_comparison_table)
from src.target import target_report
from src.validation import fold_table, make_temporal_split

warnings.filterwarnings("ignore", category=FutureWarning)


def main(args):
    # Consola de Windows (cp1252) no soporta → ni ≥: forzar UTF-8 en la salida
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    out = Path(args.results_dir)
    out.mkdir(parents=True, exist_ok=True)

    # 1. Datos ---------------------------------------------------------------
    ds = Dataset(cache=args.cache)
    raw = ds.load_df()
    df = ds.load_df_target()
    X, y = ds.split_xy(df)
    summary = target_report(raw, df)
    (out / "data_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Datos:", json.dumps(summary, indent=2, ensure_ascii=False))

    # 2-3. Cortes temporales + verificación de etiquetas ---------------------
    split = make_temporal_split(df)
    ftab = fold_table(df, split)  # incluye los asserts de "etiqueta ya conocida"
    ftab.to_csv(out / "folds.csv", index=False)
    (out / "folds.md").write_text(df_to_md(ftab), encoding="utf-8")
    print("\nCortes temporales:\n", ftab.to_string(index=False))
    print("\n[OK] Todas las etiquetas de entrenamiento se conocían en la fecha de cada corte.")

    X_dev, y_dev = X.iloc[:split.n_dev], y.iloc[:split.n_dev]

    # 4. Búsqueda en los mismos cortes --------------------------------------
    models = get_models(quick=args.quick)
    all_results = []
    for name, spec in models.items():
        n_cfg = len(ParameterGrid(spec.grid or {}))
        print(f"\n>>> {name}: {n_cfg} configuración(es) x {len(split.folds)} cortes")
        all_results.append(run_search(name, spec, X_dev, y_dev, split.folds, n_jobs=args.n_jobs))
    results = pd.concat(all_results, ignore_index=True)
    results.drop(columns=["params"]).to_csv(out / "grid_results.csv", index=False)

    # 5. Selección (solo validación) -----------------------------------------
    best = best_per_model(results)
    cmp_tab = model_comparison_table(best, len(split.folds))
    cmp_tab.to_csv(out / "model_comparison.csv", index=False)
    (out / "model_comparison.md").write_text(df_to_md(cmp_tab), encoding="utf-8")
    print(f"\nMejor configuración por modelo (métrica principal: {PRIMARY_METRIC}):\n",
          cmp_tab.to_string(index=False))

    chosen = choose_model(best)
    per_fold = chosen_per_fold_table(chosen, len(split.folds))
    (out / "chosen_per_fold.md").write_text(df_to_md(per_fold), encoding="utf-8")
    print(f"\nModelo elegido: {chosen['modelo']}  {chosen['config']}")

    # 6. Prueba final (una sola vez) -----------------------------------------
    spec = models[chosen["modelo"]]
    model, metrics, cm, y_te, y_pred = fit_and_test(spec, chosen["params"], X, y, split.final)
    # Referencias en prueba (solo informativas; no intervienen en la elección)
    baselines_test = {}
    for bname in ("baseline_mayoritaria", "baseline_tipo_queja"):
        _, baselines_test[bname], _, _, _ = fit_and_test(models[bname], {}, X, y, split.final)

    plot_confusion(cm, f"{chosen['modelo']} — bloque de prueba "
                       f"({split.final.val_start:%Y-%m-%d} → {split.final.val_end:%Y-%m-%d})",
                   out / "confusion_matrix.png")
    final_md = final_tables(chosen["modelo"], chosen["config"], metrics, cm,
                            n_test=len(y_te), pos_rate=float(y_te.mean()),
                            baselines=baselines_test)
    (out / "final_test.md").write_text(final_md, encoding="utf-8")
    (out / "chosen_model.json").write_text(json.dumps({
        "modelo": chosen["modelo"], "hiperparametros": chosen["config"],
        f"{PRIMARY_METRIC}_validacion_media": float(chosen[f"{PRIMARY_METRIC}_mean"]),
        "metricas_prueba": {k: float(v) for k, v in metrics.items()},
        "matriz_confusion_[[TN,FP],[FN,TP]]": cm.tolist()}, indent=2, ensure_ascii=False),
        encoding="utf-8")
    print("\nResultado en prueba final:\n", final_md)

    # Opcionales -------------------------------------------------------------
    if args.mlflow:
        from src.tracking import log_experiment
        log_experiment(best, len(split.folds), chosen["modelo"], chosen["params"],
                       metrics, model, out)
        print("[OK] Corridas registradas en MLflow (mlflow ui para verlas).")

    if args.update_readme:
        data_md = "\n".join(f"- **{k}**: {v}" for k, v in summary.items())
        fill_readme(ROOT / "README.md", {
            "data_summary": data_md, "folds": df_to_md(ftab),
            "model_comparison": df_to_md(cmp_tab), "chosen_per_fold": df_to_md(per_fold),
            "final_test": final_md})
        print("[OK] README.md actualizado con las tablas.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="NYC 311: ¿se cierra en < 24 h?")
    p.add_argument("--cache", default=None, help="ruta del JSON de caché (por defecto data/)")
    p.add_argument("--results-dir", default=str(RESULTS_DIR))
    p.add_argument("--quick", action="store_true", help="rejillas reducidas (solo para probar)")
    p.add_argument("--n-jobs", type=int, default=-1)
    p.add_argument("--mlflow", action="store_true", help="registrar corridas en MLflow")
    p.add_argument("--update-readme", action="store_true",
                   help="rellenar las tablas del README con estos resultados")
    main(p.parse_args())
