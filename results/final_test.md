**Modelo elegido:** `regresion_logistica` con `{"C": 10, "class_weight": null}`  
**Bloque de prueba:** 6,141 solicitudes (57.1% con P_24h = 1)

| Métrica | regresion_logistica | baseline_mayoritaria | baseline_tipo_queja |
|---|---|---|---|
| roc_auc | 0.939 | 0.500 | 0.929 |
| average_precision | 0.956 | 0.571 | 0.946 |
| f1_macro | 0.861 | 0.364 | 0.862 |
| balanced_accuracy | 0.868 | 0.500 | 0.866 |
| accuracy | 0.862 | 0.571 | 0.863 |
| precision | 0.925 | 0.571 | 0.911 |
| recall | 0.826 | 1.000 | 0.842 |
| f1 | 0.873 | 0.727 | 0.875 |

**Matriz de confusión** (clase positiva = se cierra en < 24 h):

|  | Predicho ≥ 24 h (0) | Predicho < 24 h (1) |
|---|---|---|
| **Real ≥ 24 h (0)** | TN = 2399 | FP = 234 |
| **Real < 24 h (1)** | FN = 612 | TP = 2896 |