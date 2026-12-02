**Modelo elegido:** `regresion_logistica` con `{"C": 10, "class_weight": null}`  
**Bloque de prueba:** 6,141 solicitudes (57.1% con P_24h = 1)

| Métrica | regresion_logistica | baseline_mayoritaria |
|---|---|---|
| roc_auc | 0.939 | 0.500 |
| average_precision | 0.956 | 0.571 |
| f1_macro | 0.861 | 0.364 |
| balanced_accuracy | 0.868 | 0.500 |
| accuracy | 0.862 | 0.571 |
| precision | 0.925 | 0.571 |
| recall | 0.826 | 1.000 |
| f1 | 0.873 | 0.727 |

**Matriz de confusión** (clase positiva = se cierra en < 24 h):

|  | Predicho ≥ 24 h (0) | Predicho < 24 h (1) |
|---|---|---|
| **Real ≥ 24 h (0)** | TN = 2397 | FP = 236 |
| **Real < 24 h (1)** | FN = 609 | TP = 2899 |