# NYC 311: ¿una solicitud se cerrará en menos de 24 horas?

Proyecto Final

Introducción a IA y ML · Equipo: Ceviche de coliflor

| Integrante | Usuario de GitHub |
|---|---|
| Oliver Rodriguez Pinedo | Azfanatic |
| Dante Tlacaelel Mendoza Alcantar | KaelMendoza |


---

## 1. Objetivo, fuente de datos y target

**Objetivo.** Determinar qué modelo de clasificación predice mejor, *en el momento en
que se registra* una solicitud al 311 de Nueva York, si se cerrará en menos de 24 horas.

**Fuente.** [NYC 311 Service Requests](https://data.cityofnewyork.us/resource/erm2-nwe9.json)
(API Socrata de NYC Open Data). Igual que en el tema 05: solicitudes creadas en enero de
2025, muestra del ~10 % (`unique_key like '%0'`). Columnas descargadas: `unique_key`,
`created_date`, `closed_date`, `complaint_type`, `borough`, `open_data_channel_type`,
`location_type`. La consulta exacta está en [`src/config.py`](src/config.py).

**Target `P_24h`** (el mismo de clase, [`src/target.py`](src/target.py)):

```
duración = closed_date − created_date
se descartan: sin closed_date (siguen abiertas) y duración ≤ 150 s
P_24h = 1  si duración < 24 h      (cierre rápido)
P_24h = 0  si duración ≥ 24 h      (cierre lento)
```

Resumen de los datos de esta corrida:

<!-- BEGIN:data_summary -->
- **filas_descargadas**: 34812
- **sin_closed_date**: 273
- **duracion_<=_150s_o_negativa**: 631
- **filas_usadas**: 33908
- **primera_solicitud**: 2025-01-01 00:00:17
- **ultima_solicitud**: 2025-01-31 23:59:00
- **proporcion_P_24h_1**: 0.566
<!-- END:data_summary -->

## 2. Dependencias y cómo reproducir

Requiere Python ≥ 3.10. Dependencias: `numpy`, `pandas`, `scikit-learn`, `matplotlib`,
`requests` (opcional: `mlflow`, `pytest`).

```bash
git clone <URL-DE-ESTE-REPOSITORIO> && cd nyc311-p24h

# Opción A (uv, como en clase)
uv sync                       # añade --extra mlflow si quieres MLflow

# Opción B (pip)
python -m venv .venv && source .venv/bin/activate (.\.venv\Scripts\Activate.ps1  para psl en VSCode)
pip install -r requirements.txt

# Experimento completo (descargmlflow --versiona los datos la primera vez)
python train.py --update-readme
```

**Datos.** No se versionan. `train.py` los descarga de la API (paginado, con
reintentos) y los guarda en `data/nyc311_enero2025.json`; las ejecuciones siguientes usan
esa caché. Opcional: exportar `SOCRATA_APP_TOKEN` para evitar límites de la API.
Semilla fija (`SEED = 42`) en `src/config.py`.

Opciones de `train.py`: `--quick` (rejillas mínimas, solo para probar), `--mlflow`,
`--update-readme`, `--n-jobs N`, `--cache RUTA`, `--results-dir RUTA`.
Salidas en `results/`: tablas `.md/.csv`, `grid_results.csv` (todas las configuraciones
en todos los cortes), `confusion_matrix.png`, `chosen_model.json`.

Pruebas de la validación temporal (detectan fuga de etiquetas): `python tests/test_validation.py`.

## 3. Diseño de la validación temporal

Solicitudes ordenadas por `created_date`; todos los cortes caen en **fronteras de día**.

```
|<------------------- desarrollo -------------------->|<-- prueba final -->|
|  Corte k:  [ entrenamiento 14 d ][hueco 1 d][val 3 d]  |  últimos 7 días    |
```

| Parámetro | Valor | Justificación |
|---|---|---|
| Bloque de prueba | últimos **7 días** | Una semana completa: incluye todos los días de la semana (hay estacionalidad semanal) y queda intacta hasta el final. |
| Método | `TimeSeriesSplit` de scikit-learn aplicado al eje de **días** (`n_splits=3`, `test_size=3`, `gap=1`, `max_train_size=14`) y luego convertido a filas | Ventana deslizante recomendada para series de tiempo. Aplicarlo a días (no a filas) hace que el hueco se mida en tiempo real, no en número de solicitudes. |
| Ventana de entrenamiento | **14 días** deslizantes | Idéntica en los 3 cortes (comparables) y múltiplo de 7 (cada ventana contiene cada día de la semana dos veces). Una ventana deslizante, a diferencia de una creciente, no arrastra para siempre el 1 de enero (Año Nuevo, posiblemente atípico; solo el corte 1 lo incluye). |
| Validación | **3 días** por corte | Suficiente para estimar la métrica y permite 3 cortes que no se traslapan entre sí, dentro de un solo mes de datos. |
| Hueco (*gap*) | **1 día** (24 h) | Ver sección 4: es el horizonte del target. |
| Entrenamiento final | Misma ventana de 14 días, terminando 1 día antes de la prueba | Se reentrena con el protocolo que se validó. |

<!-- BEGIN:folds -->
| Corte | Entrenamiento | n_train | %P24h train | Hueco | Evaluación | n_eval | %P24h eval | Filas en hueco | Sin etiqueta al corte (sin hueco) |
|---|---|---|---|---|---|---|---|---|---|
| Corte 1 | 2025-01-01 → 2025-01-14 | 17464 | 61.3 | 2025-01-15 | 2025-01-16 → 2025-01-18 | 2692 | 54.1 | 976 | 625 |
| Corte 2 | 2025-01-04 → 2025-01-17 | 16848 | 59.4 | 2025-01-18 | 2025-01-19 → 2025-01-21 | 3035 | 44.6 | 761 | 402 |
| Corte 3 | 2025-01-07 → 2025-01-20 | 15473 | 57.3 | 2025-01-21 | 2025-01-22 → 2025-01-24 | 3600 | 46.4 | 1361 | 1011 |
| Final (prueba) | 2025-01-10 → 2025-01-23 | 15024 | 54.0 | 2025-01-24 | 2025-01-25 → 2025-01-31 | 6141 | 57.1 | 1194 | 842 |
<!-- END:folds -->

`%P24h` es el porcentaje de solicitudes con `P_24h = 1`. Las dos últimas columnas se
explican en la sección 4.

## 4. Información disponible y verificación de etiquetas

**Variables que sí se conocen al registrar la solicitud** (las únicas usadas):
`complaint_type`, `borough`, `open_data_channel_type`, `location_type` y, derivadas de
`created_date`, la hora (como seno/coseno, porque es cíclica) y el día de la semana.

**Variables que NO se usan** porque solo existen después: `closed_date` (es el target),
`status`, `resolution_description`, `resolution_action_updated_date`. Tampoco `due_date`
(la fija la agencia según su procedimiento y no podemos garantizar cuándo se asigna).

**¿Cuándo se conoce la etiqueta de una solicitud creada en `t`?**

* Si cierra en < 24 h (`P_24h = 1`): en `closed_date`.
* Si no (`P_24h = 0`): en `t + 24 h`, momento en que sigue abierta.

Es decir, `label_known_at = min(closed_date, created_date + 24 h)` (columna calculada en
`make_target`). En el corte, que es el inicio del primer día de validación, solo se
puede entrenar con lo que cumpla `label_known_at ≤ corte`.

**Por qué el hueco de 24 h.** Si el entrenamiento llegara hasta el corte, las
solicitudes de las últimas 24 h aún no tendrían etiqueta, y las únicas "conocidas"
serían las que ya cerraron (todas `P_24h = 1`): se sesgaría el entrenamiento hacia la
clase positiva. La columna *Sin etiqueta al corte (sin hueco)* de la tabla anterior
cuenta cuántas solicitudes estarían en esa situación en cada corte.

**Cómo se verificó.** `check_labels_known` ([`src/validation.py`](src/validation.py))
comprueba con `assert`, en cada corte y en el final: (i) entrenamiento y validación no
comparten filas, (ii) todo el entrenamiento es anterior al corte, (iii)
`label_known_at ≤ corte` para **todas** las filas de entrenamiento y (iv) cada
solicitud de entrenamiento tiene ≥ 24 h de antigüedad en el corte. `train.py` falla si
alguno se rompe, y `tests/test_validation.py` incluye una prueba que inyecta una fuga a
propósito para confirmar que se detecta.

**Preprocesamiento (dentro del `Pipeline`, ajustado solo con el entrenamiento de cada corte):**

| Paso | Decisión | Cambio vs. tema 05 |
|---|---|---|
| Imputación numérica | Mediana | `KNNImputer` → mediana. Las numéricas salen de `created_date` (siempre presente), así que no hay nada que imputar y KNN solo añadía costo. |
| Imputación categórica | Constante `"sin_dato"` | Igual. |
| Codificación | `OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=10)` | Se agrupan las categorías raras y las **no vistas** en el entrenamiento (frecuentes al avanzar en el tiempo) caen en "infrecuente". |
| Escalado | `StandardScaler` sobre `hour_sin`, `hour_cos` | `hour` → seno/coseno (23 h y 0 h quedan cerca). |

## 5. Modelos, hiperparámetros y justificación

Todos usan el mismo preprocesador y se evalúan con **los mismos 3 cortes**
(`GridSearchCV` con los cortes como `cv`, `refit=False`). Rejillas completas en
[`src/models.py`](src/models.py). Lo de "esperamos" es la hipótesis previa a ver resultados.

| Modelo | Hiperparámetros probados | Ventaja esperada con estos datos | Limitación esperada |
|---|---|---|---|
| **Referencia mayoritaria** (`DummyClassifier`) | — | Piso mínimo: acierta lo que acierta "siempre predecir la clase más común". | No usa ninguna variable. |
| **Referencia estratificada** | — | Predice al azar con las proporciones del entrenamiento (AUC ≈ 0.5). | Igual. |
| **Regresión logística** | `C` ∈ {0.01, 0.1, 1, 10}; `class_weight` ∈ {None, balanced} | Esperamos que la mayor parte de la señal esté en `complaint_type` (qué tipo de queja), un efecto casi aditivo que un modelo lineal captura bien con muchas variables *dummy*. Rápida, estable e interpretable (coeficientes por tipo de queja). | No modela interacciones (p. ej. tipo × hora × borough). |
| **Bosque aleatorio** | `n_estimators`=200; `max_depth` ∈ {8, 16, None}; `min_samples_leaf` ∈ {1, 5, 20} | Captura interacciones y no linealidades sin escalar; robusto a categorías raras. | Con muchas columnas *one-hot* los árboles se fragmentan; con hojas pequeñas sobreajusta; no extrapola si el patrón cambia en el tiempo. |
| **SVM (RBF)** | `C` ∈ {0.1, 1, 10}; `gamma` ∈ {"scale", 0.01} | Frontera no lineal flexible con pocas decenas de miles de filas. | Costo cuadrático en *n* y muy sensible a `C`/`gamma`; no da probabilidades nativas (el AUC usa `decision_function`). |
| **KNN** | `n_neighbors` ∈ {5, 15, 31, 61}; `weights` ∈ {uniform, distance} | Sin supuestos; con variables casi todas categóricas equivale a estimar la tasa de cierre rápido por combinación de atributos. | Distancias poco informativas en espacio *one-hot* (muchos empates), sensible a la dimensión y lento al predecir. |

Total: 31 configuraciones de modelos + 2 referencias, cada una evaluada en los 3 cortes (≈ 100 ajustes).

## 6. Métrica principal (definida antes de comparar)

**Métrica principal: ROC-AUC** (media en los 3 cortes de validación; desempate por menor
desviación entre cortes).

* **Independiente del umbral:** mide qué tan bien el modelo *ordena* las solicitudes
  de cierre lento a rápido, sin atar la comparación a un corte de 0.5 que no
  necesariamente es el adecuado para todos los modelos.
* **Robusta a cambios en la proporción de clases entre periodos:** con datos
  temporales `%P24h` varía de un corte a otro (ver tabla 3) y la *accuracy* se
  movería solo por eso.
* **Compatible con las referencias:** el azar da 0.5.

Se reportan además `f1_macro`, `balanced_accuracy`, `precision`, `recall`, `accuracy`
y `average_precision`, **solo como apoyo**. La matriz de confusión del modelo elegido
usa el umbral por defecto de `predict` (0.5 en probabilidad / 0 en `decision_function`).

**Regla de selección:** modelo (no referencia) con mayor ROC-AUC medio en los cortes de
validación y con su mejor configuración. El bloque de prueba no interviene en la
elección; el modelo elegido se evalúa **una sola vez** en él.

## 7. Resultados

### 7.1 Mejor configuración de cada modelo, por corte

<!-- BEGIN:model_comparison -->
| Modelo | Configuración | roc_auc corte 1 | roc_auc corte 2 | roc_auc corte 3 | roc_auc media ± std | f1_macro (media) | balanced_accuracy (media) | precision (media) | recall (media) | accuracy (media) |
|---|---|---|---|---|---|---|---|---|---|---|
| regresion_logistica | `{"C": 10, "class_weight": null}` | 0.945 | 0.921 | 0.933 | 0.933 ± 0.010 | 0.878 | 0.876 | 0.928 | 0.814 | 0.880 |
| bosque_aleatorio | `{"max_depth": null, "min_samples_leaf": 5, "n_estimators": 200}` | 0.945 | 0.919 | 0.930 | 0.931 ± 0.011 | 0.878 | 0.876 | 0.944 | 0.798 | 0.880 |
| baseline_tipo_queja | `(sin hiperparámetros)` | 0.943 | 0.906 | 0.924 | 0.924 ± 0.015 | 0.879 | 0.877 | 0.927 | 0.817 | 0.881 |
| svm_rbf | `{"C": 1, "gamma": "scale"}` | 0.937 | 0.907 | 0.923 | 0.922 ± 0.012 | 0.883 | 0.881 | 0.939 | 0.812 | 0.885 |
| knn | `{"n_neighbors": 31, "weights": "uniform"}` | 0.934 | 0.908 | 0.918 | 0.920 ± 0.011 | 0.859 | 0.859 | 0.890 | 0.810 | 0.861 |
| baseline_estratificada | `(sin hiperparámetros)` | 0.515 | 0.490 | 0.502 | 0.502 ± 0.010 | 0.497 | 0.502 | 0.486 | 0.589 | 0.501 |
| baseline_mayoritaria | `(sin hiperparámetros)` | 0.500 | 0.500 | 0.500 | 0.500 ± 0.000 | 0.326 | 0.500 | 0.484 | 1.000 | 0.484 |
<!-- END:model_comparison -->

La std es entre los 3 cortes (poblacional). Con solo 3 cortes cortos, diferencias
pequeñas entre modelos son ruido: conviene comparar la diferencia contra esa std.

### 7.2 Modelo elegido: todas las métricas por corte

<!-- BEGIN:chosen_per_fold -->
| Métrica | Corte 1 | Corte 2 | Corte 3 | Media | Std |
|---|---|---|---|---|---|
| roc_auc | 0.945 | 0.921 | 0.933 | 0.933 | 0.010 |
| average_precision | 0.953 | 0.927 | 0.941 | 0.940 | 0.011 |
| f1_macro | 0.887 | 0.868 | 0.879 | 0.878 | 0.008 |
| balanced_accuracy | 0.889 | 0.864 | 0.876 | 0.876 | 0.010 |
| accuracy | 0.887 | 0.872 | 0.882 | 0.880 | 0.006 |
| precision | 0.921 | 0.916 | 0.946 | 0.928 | 0.013 |
| recall | 0.865 | 0.786 | 0.790 | 0.814 | 0.037 |
| f1 | 0.892 | 0.846 | 0.861 | 0.866 | 0.019 |
<!-- END:chosen_per_fold -->

### 7.3 Resultado final en el bloque de prueba

<!-- BEGIN:final_test -->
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
<!-- END:final_test -->

![Matriz de confusión](results/confusion_matrix.png)

### 7.4 Qué significa cada error

La clase positiva es **"se cierra en < 24 h"**.

| Celda | Significado en este problema | Consecuencia |
|---|---|---|
| **TP** | Predijo cierre rápido y fue rápido. | Expectativa correcta. |
| **TN** | Predijo cierre lento y fue lento. | Se puede anticipar al ciudadano o dar seguimiento a tiempo. |
| **FP** (falso positivo) | Predijo cierre en < 24 h pero tardó ≥ 24 h. | **Promesa incumplida:** el ciudadano espera una respuesta rápida que no llega y la solicitud no recibe seguimiento. En nuestro planteamiento es el error más costoso. |
| **FN** (falso negativo) | Predijo ≥ 24 h pero cerró en < 24 h. | Falsa alarma: se escala o se avisa una demora que no ocurrió. Costo operativo, daño menor al ciudadano. |

Por eso, además del AUC, vigilamos la **precision** (cuando el modelo dice "< 24 h",
¿qué tan seguido acierta?). Si en un uso real el costo relativo fuera otro, bastaría con
mover el umbral de decisión.

### 7.5 Conclusión

1. Modelo ganador y margen. Entre las 31 configuraciones de los 4 modelos, la regresión logística con C = 10 y sin class_weight obtuvo el mayor ROC-AUC medio en validación: 0.933 ± 0.010. Las diferencias en la media son pequeñas: bosque aleatorio -0.002 (0.931), SVM -0.011 (0.922) y KNN -0.013 (0.920), del orden de la desviación entre cortes (0.010 a 0.015). Pero esa desviación viene sobre todo de que los cortes no son igual de difíciles (todos los modelos rinden más en el corte 1, ~0.94, que en el corte 2, ~0.91), no de ruido entre modelos. Comparando corte por corte, la logística quedó por encima de todos en los 3 cortes: del bosque por 0.0002, 0.0018 y 0.0032; de la SVM por 0.009 a 0.014; de KNN por 0.012 a 0.015. Con solo 3 cortes esto es consistencia, no una prueba estadística: la logística y el bosque son un empate técnico, y la logística supera de forma consistente, aunque por poco, a SVM y KNN. El mejor C (10) es el extremo de la rejilla, así que un C mayor podría rendir algo más.

2. Mejora sobre las referencias. Frente al azar la mejora es enorme: las referencias mayoritaria y estratificada dan ROC-AUC de 0.500 y 0.502, unos 0.43 menos que la logística. Pero baseline_tipo_queja, que solo usa complaint_type, ya alcanza 0.924 en validación. La logística la supera por +0.009 (ganó en los 3 cortes: +0.003, +0.015 y +0.009) y por +0.010 en prueba (0.939 contra 0.929), con average_precision 0.956 contra 0.946. En las métricas de umbral prácticamente empatan: en validación f1_macro 0.878 contra 0.879 y accuracy 0.880 contra 0.881; en prueba f1_macro 0.861 contra 0.862, accuracy 0.862 contra 0.863 y recall 0.826 contra 0.842. Lo que sí gana la logística es precision (0.925 contra 0.911 en prueba). Por tanto, casi toda la señal está en el tipo de queja; hora, día, borough, canal y tipo de ubicación aportan una mejora real pero pequeña en el ordenamiento (AUC).

3. Consistencia entre validación y prueba. El ordenamiento se sostiene o mejora: ROC-AUC 0.933 en validación y 0.939 en prueba, y average_precision de 0.940 a 0.956, por lo que no hay señal de sobreajuste a la selección. Las métricas de umbral sí bajan: accuracy de 0.880 a 0.862 y f1_macro de 0.878 a 0.861. Al descomponer, el recall sube un poco (0.814 a 0.826) y la precision se mantiene (0.928 a 0.925), pero la especificidad (2 × balanced_accuracy − recall) baja de 0.938 a 0.911, es decir, la tasa de falsos positivos pasa de ~6.2 % a 8.9 %. La referencia baseline_tipo_queja muestra la misma caída (accuracy 0.881 a 0.863, precision 0.927 a 0.911), lo que apunta a que el cambio viene del periodo y no del modelo: la prueba es una semana completa con 57.1 % de P_24h = 1, frente a 54.1, 44.6 y 46.4 % en los cortes de validación. Como el AUC no cae, el problema está en dónde queda el umbral de 0.5 con esa semana y no en la capacidad de ordenar. No se analizó qué cambió exactamente (por ejemplo, la mezcla de tipos de queja o el efecto de fin de semana), así que esta explicación es una hipótesis.

4. Error dominante. En la matriz de confusión predominan los falsos negativos: FN = 612 contra FP = 234 (2.6 veces más), de 6,141 solicitudes (10.0 % contra 3.8 %). El modelo es conservador: se le escapa el 17.4 % de las solicitudes que sí cierran en < 24 h (612 de 3,508) y solo el 7.5 % de sus predicciones de "< 24 h" resulta equivocado (234 de 3,130, el complemento de la precision de 0.925). Según la sección 7.4 el falso positivo (promesa incumplida) es el error más costoso, así que el perfil es favorable: el error más frecuente es el de menor daño (falsa alarma, costo operativo). Si se priorizara aún más evitar promesas incumplidas, convendría subir el umbral a costa de más FN; bajarlo haría lo contrario.

5. Hipótesis de la sección 5.

Regresión logística: se cumplió la ventaja esperada (la señal está en complaint_type y un modelo lineal la capta bien) y fue la ganadora en validación. La limitación (no modela interacciones) no se hizo visible: el bosque, que sí las capta, no la superó.
Bosque aleatorio: la ventaja esperada (interacciones y no linealidades) no se tradujo en mejora (0.931 contra 0.933). Tuvo la mayor precision (0.944) pero el menor recall (0.798) entre los modelos reales; su mejor configuración fue sin límite de profundidad y min_samples_leaf = 5.
SVM (RBF): no superó a la logística en ROC-AUC (0.922), aunque tuvo la mayor accuracy y f1_macro medias (0.885 y 0.883), con un costo de cómputo mayor.
KNN: quedó último entre los modelos reales (ROC-AUC 0.920, f1_macro 0.859), coherente con la limitación esperada de las distancias en espacio one-hot.
Referencias: ambas de azar rondan 0.50 de ROC-AUC, como se esperaba, y la de tipo de queja resultó ser una referencia muy fuerte.

En resumen, con estas variables el problema está dominado por el tipo de queja: un modelo más complejo no aporta mejora detectable con 3 cortes de 3 días, y la regresión logística es una elección adecuada y fácil de explicar.

## 8. Limitaciones

* **Un solo mes y muestra del 10 %.** Enero incluye Año Nuevo, el feriado del 20 de
  enero y clima invernal; los resultados no se generalizan a otros meses.
* **Selección del target con información futura.** Se descartan solicitudes sin
  `closed_date` (aún abiertas al descargar, más probablemente lentas) y las de ≤ 150 s.
  Eso hace que el `%P24h` observado sea mayor que el real y que el filtro de 150 s no se
  pueda aplicar al predecir en vivo. Se mantuvo igual que en clase.
* **Pocas variables.** Solo 4 categóricas y hora/día. `agency`, `descriptor` o
  `incident_zip` también se conocen al registrar y probablemente ayudarían; incluirlas
  exige cambiar la consulta y volver a descargar.
* **Tres cortes de 3 días** dan una estimación ruidosa de la métrica.

## 9. Contribuciones

Se genera con `python scripts/contributions.py` (usa `git log`; unifica identidades con
`.mailmap`). Pegar el resultado aquí y añadir qué hizo cada quien:

| Integrante | Commits | Contribución sustantiva (código / validación / análisis / documentación) |
|---|---:|---|
| TODO | TODO | TODO |
| TODO | TODO | TODO |
| TODO | TODO | TODO |

## 10. Estructura del repositorio

```
train.py                  # punto de entrada
src/config.py             # parámetros: API, variables, cortes, métrica principal
src/io.py                 # descarga + caché + carga
src/target.py             # P_24h, label_known_at y variables al registrar
src/preprocessor.py       # imputación + codificación + escalado
src/validation.py         # cortes temporales y verificación de etiquetas
src/models.py             # modelos, referencias y rejillas
src/evaluation.py         # búsqueda en cortes, selección, prueba final
src/report.py             # tablas y relleno del README
src/tracking.py           # (opcional) MLflow
scripts/                  # datos sintéticos (solo pruebas) y tabla de contribuciones
tests/test_validation.py  # pruebas anti-fuga
results/                  # salidas de train.py
```

## 11. (Opcional) Versionamiento con MLflow

```bash
uv sync --extra mlflow          # o: pip install "mlflow>=3.0,<4"
python train.py --mlflow
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Ambos comandos se ejecutan desde la raíz del repo (la ruta de la base de datos es
relativa). Se usa SQLite porque MLflow 3.x ya no acepta el almacenamiento por archivos
(`mlruns/`). Se crean `mlflow.db` y la carpeta `mlartifacts/`, ambas ignoradas por git.

Registra una corrida por modelo (mejor configuración, métricas por corte con `step` =
número de corte) y una corrida `FINAL_<modelo>` con las métricas de prueba, los
artefactos de `results/` y el modelo entrenado.
