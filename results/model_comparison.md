| Modelo | Configuración | roc_auc corte 1 | roc_auc corte 2 | roc_auc corte 3 | roc_auc media ± std | f1_macro (media) | balanced_accuracy (media) | precision (media) | recall (media) | accuracy (media) |
|---|---|---|---|---|---|---|---|---|---|---|
| regresion_logistica | `{"C": 10, "class_weight": null}` | 0.945 | 0.921 | 0.933 | 0.933 ± 0.010 | 0.878 | 0.876 | 0.928 | 0.814 | 0.880 |
| bosque_aleatorio | `{"max_depth": null, "min_samples_leaf": 5, "n_estimators": 200}` | 0.945 | 0.919 | 0.930 | 0.931 ± 0.011 | 0.878 | 0.876 | 0.944 | 0.798 | 0.880 |
| baseline_tipo_queja | `(sin hiperparámetros)` | 0.943 | 0.906 | 0.924 | 0.924 ± 0.015 | 0.879 | 0.877 | 0.927 | 0.817 | 0.881 |
| svm_rbf | `{"C": 1, "gamma": "scale"}` | 0.937 | 0.907 | 0.923 | 0.922 ± 0.012 | 0.883 | 0.881 | 0.939 | 0.812 | 0.885 |
| knn | `{"n_neighbors": 31, "weights": "uniform"}` | 0.934 | 0.908 | 0.918 | 0.920 ± 0.011 | 0.859 | 0.859 | 0.890 | 0.810 | 0.861 |
| baseline_estratificada | `(sin hiperparámetros)` | 0.515 | 0.490 | 0.502 | 0.502 ± 0.010 | 0.497 | 0.502 | 0.486 | 0.589 | 0.501 |
| baseline_mayoritaria | `(sin hiperparámetros)` | 0.500 | 0.500 | 0.500 | 0.500 ± 0.000 | 0.326 | 0.500 | 0.484 | 1.000 | 0.484 |