# NYC 311: ¿una solicitud se cerrará en menos de 24 horas?

## Proyecto Final

**Introducción a IA y ML · Equipo: Ceviche de coliflor**

| Integrante | Usuario de GitHub |
|---|---|
| Oliver Rodriguez Pinedo | Azfanatic |
| Dante Tlacaelel Mendoza Alcantar | KaelMendoza |

---

## 1. ¿De qué trata el proyecto?

En este proyecto buscamos responder una pregunta: ¿es posible saber, desde el momento en que alguien registra una solicitud al servicio 311 de Nueva York, si esta se resolverá en menos de 24 horas?

Para intentar responderla, trabajamos con diferentes modelos de clasificación y comparamos sus resultados para identificar cuál ofrece las mejores predicciones.

Los datos se obtuvieron de **[NYC 311 Service Requests](https://data.cityofnewyork.us/resource/erm2-nwe9.json)**, mediante la API de NYC Open Data. Trabajamos con solicitudes registradas durante enero de 2025 y utilizamos aproximadamente el 10 % de los registros, siguiendo el mismo criterio que en el tema 05 (`unique_key like '%0'`).

Las columnas descargadas fueron: `unique_key`, `created_date`, `closed_date`, `complaint_type`, `borough`, `open_data_channel_type` y `location_type`. La consulta completa se encuentra en [`src/config.py`](src/config.py).

### ¿Cómo definimos lo que queremos predecir?

La variable objetivo es `P_24h`, que indica si una solicitud se cerró antes de cumplir 24 horas desde su registro.

Para construirla calculamos la diferencia entre `closed_date` y `created_date`:

```text
duración = closed_date - created_date

Se descartan:
- Solicitudes sin closed_date (siguen abiertas).
- Solicitudes con duración menor o igual a 150 segundos.

P_24h = 1  si la duración es menor a 24 horas.
P_24h = 0  si la duración es igual o mayor a 24 horas.
```

Esta definición es la misma que utilizamos en clase y está implementada en [`src/target.py`](src/target.py).

Después de aplicar estos filtros, obtuvimos los siguientes datos:

<!-- BEGIN:data_summary -->
- **filas_descargadas**: 34812
- **sin_closed_date**: 273
- **duracion_<=_150s_o_negativa**: 631
- **filas_usadas**: 33908
- **primera_solicitud**: 2025-01-01 00:00:17
- **ultima_solicitud**: 2025-01-31 23:59:00
- **proporcion_P_24h_1**: 0.566
<!-- END:data_summary -->

Esto significa que aproximadamente el 56.6 % de las solicitudes utilizadas en el proyecto se cerraron en menos de 24 horas.

---

## 2. Cómo ejecutar el proyecto

Para reproducir los experimentos se necesita Python 3.10 o superior.

Las dependencias principales son `numpy`, `pandas`, `scikit-learn`, `matplotlib` y `requests`. También utilizamos Streamlit y Plotly para mostrar los resultados en un dashboard interactivo.

Primero, hay que clonar el repositorio:

```bash
git clone <URL-DE-ESTE-REPOSITORIO>
cd nyc311-p24h
```

Después se puede preparar el entorno de dos maneras.

**Opción A: utilizando uv (como vimos en clase)**

```bash
uv sync
```

Si se quiere utilizar MLflow, se puede agregar la opción `--extra mlflow`.

**Opción B: utilizando pip**

En Windows (PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

En Linux o macOS:

```bash
python -m venv .venv
source .venv/bin/activate
```

Instalamos las dependencias:

```bash
pip install -r requirements.txt
```

Para ejecutar el entrenamiento y generar los resultados:

```bash
python train.py --update-readme
```

Y para iniciar el dashboard:

```bash
python -m streamlit run app.py
```

### Sobre los datos y el entrenamiento

Los datos no están incluidos en el repositorio. La primera vez que se ejecuta `train.py`, el programa los descarga directamente de la API de NYC Open Data y los guarda en `data/nyc311_enero2025.json`.

En las siguientes ejecuciones se utiliza ese archivo como caché, por lo que no es necesario descargar todo nuevamente. También se puede configurar `SOCRATA_APP_TOKEN` para evitar algunas limitaciones de la API.

Utilizamos una semilla fija (`SEED = 42`), definida en `src/config.py`, para mantener la reproducibilidad de los experimentos.

Algunas opciones adicionales de `train.py` son:

- `--quick`: utiliza rejillas de hiperparámetros más pequeñas para hacer pruebas rápidas.
- `--mlflow`: activa el registro de experimentos.
- `--update-readme`: actualiza las tablas de resultados dentro de este README.
- `--n-jobs N`: establece el número de procesos utilizados.
- `--cache RUTA`: permite indicar otra ubicación para los datos.
- `--results-dir RUTA`: permite cambiar la carpeta donde se guardan los resultados.

Los resultados se almacenan en `results/`. Ahí se generan las tablas en formato CSV y Markdown, los resultados de todas las configuraciones probadas, la matriz de confusión y la información del modelo seleccionado.

También incluimos una prueba para comprobar que la validación no tenga fugas de información:

```bash
python tests/test_validation.py
```

---

## 3. Cómo organizamos la validación

Uno de los puntos importantes del proyecto fue evitar que los modelos aprendieran utilizando información que todavía no estaría disponible al momento de hacer una predicción.

Por eso, en lugar de dividir los datos aleatoriamente, ordenamos las solicitudes por fecha de creación y realizamos una validación temporal. De esta manera, siempre entrenamos con solicitudes anteriores y evaluamos con solicitudes posteriores.

La prueba final se dejó separada desde el principio: utilizamos los últimos siete días de enero y no los usamos para elegir los modelos.

El esquema general fue el siguiente:

```text
|<---------------- desarrollo -------------------->|<-- prueba final -->|

Corte 1: [ entrenamiento 14 d ][gap 1 d][validación 3 d]
Corte 2: [ entrenamiento 14 d ][gap 1 d][validación 3 d]
Corte 3: [ entrenamiento 14 d ][gap 1 d][validación 3 d]

                                                    [ últimos 7 días ]
```

Para realizar esta división utilizamos `TimeSeriesSplit` de scikit-learn, aplicado sobre los días y no directamente sobre las filas.

| Parámetro | Valor | Motivo |
|---|---|---|
| Prueba final | Últimos 7 días | Incluye una semana completa y permite evaluar el modelo con datos que no participaron en su selección. |
| Número de cortes | 3 | Permite comparar los modelos en diferentes periodos. |
| Entrenamiento | 14 días | Utilizamos ventanas del mismo tamaño para que los cortes sean comparables. |
| Validación | 3 días | Permite evaluar cada configuración en periodos posteriores al entrenamiento. |
| Gap | 1 día (24 horas) | Evita utilizar solicitudes cuya etiqueta todavía no se conoce. |

La ventana de entrenamiento es deslizante, es decir, va avanzando conforme cambia el periodo evaluado. Esto también evita depender demasiado de los primeros días de enero, que podrían tener un comportamiento diferente al resto del mes.

Los periodos y cantidades obtenidos fueron los siguientes:

<!-- BEGIN:folds -->
| Corte | Entrenamiento | n_train | %P24h train | Hueco | Evaluación | n_eval | %P24h eval | Filas en hueco | Sin etiqueta al corte (sin hueco) |
|---|---|---|---|---|---|---|---|---|---|
| Corte 1 | 2025-01-01 → 2025-01-14 | 17464 | 61.3 | 2025-01-15 | 2025-01-16 → 2025-01-18 | 2692 | 54.1 | 976 | 625 |
| Corte 2 | 2025-01-04 → 2025-01-17 | 16848 | 59.4 | 2025-01-18 | 2025-01-19 → 2025-01-21 | 3035 | 44.6 | 761 | 402 |
| Corte 3 | 2025-01-07 → 2025-01-20 | 15473 | 57.3 | 2025-01-21 | 2025-01-22 → 2025-01-24 | 3600 | 46.4 | 1361 | 1011 |
| Final (prueba) | 2025-01-10 → 2025-01-23 | 15024 | 54.0 | 2025-01-24 | 2025-01-25 → 2025-01-31 | 6141 | 57.1 | 1194 | 842 |
<!-- END:folds -->

`%P24h` representa el porcentaje de solicitudes con `P_24h = 1`.

---

## 4. Evitar que el modelo utilice información del futuro

Otro aspecto que tuvimos que cuidar fue seleccionar correctamente las variables que utiliza cada modelo.

Nuestro objetivo es predecir el tiempo de cierre cuando se registra una solicitud. Por lo tanto, no tendría sentido utilizar datos que solamente conocemos después de que el problema ya fue atendido.

Las variables que sí utilizamos son:

- `complaint_type`
- `borough`
- `open_data_channel_type`
- `location_type`
- Hora de creación, representada mediante seno y coseno.
- Día de la semana.

Por otro lado, dejamos fuera variables como `closed_date`, `status`, `resolution_description` y `resolution_action_updated_date`, ya que contienen información posterior al registro. También excluimos `due_date`, porque no podemos garantizar en qué momento se asigna.

### ¿Cómo sabemos cuándo una etiqueta ya está disponible?

Este fue un detalle importante para construir correctamente los cortes temporales.

Si una solicitud se cierra antes de 24 horas, conocemos su etiqueta en el momento de su cierre. Si no se cierra durante ese periodo, sabemos que pertenece a la clase lenta cuando cumple las 24 horas y continúa abierta.

Por eso calculamos:

```python
label_known_at = min(closed_date, created_date + 24h)
```

Una solicitud solamente puede utilizarse para entrenar si su etiqueta ya era conocida al momento de realizar el corte.

Aquí es donde entra el hueco de 24 horas. Si entrenáramos con solicitudes demasiado recientes, solamente tendríamos etiquetas de aquellas que ya consiguieron cerrarse, lo que introduciría un sesgo hacia los cierres rápidos.

Para evitarlo, verificamos que todas las solicitudes utilizadas para entrenar tuvieran su etiqueta disponible antes del corte.

Esta comprobación se encuentra en [`src/validation.py`](src/validation.py), mediante la función `check_labels_known`.

La función comprueba que:

1. Los datos de entrenamiento y validación no compartan registros.
2. Todas las solicitudes de entrenamiento sean anteriores al corte.
3. Todas tengan una etiqueta conocida antes del corte.
4. Cada solicitud de entrenamiento tenga al menos 24 horas de antigüedad.

Además, incluimos una prueba que introduce intencionalmente una fuga de información para comprobar que el sistema sea capaz de detectarla.

### Preprocesamiento

El preprocesamiento también se realiza dentro de un `Pipeline`, de manera que cada transformación se ajusta únicamente con los datos de entrenamiento de cada corte.

| Paso | Qué utilizamos | Por qué |
|---|---|---|
| Imputación numérica | Mediana | Las variables numéricas provienen de `created_date`, que siempre está disponible. |
| Imputación categórica | `"sin_dato"` | Permite manejar registros sin información en alguna categoría. |
| Codificación | `OneHotEncoder` | Convierte las variables categóricas en columnas numéricas y agrupa categorías poco frecuentes. |
| Escalado | `StandardScaler` | Se utiliza en `hour_sin` y `hour_cos` para mantener una escala comparable. |

También cambiamos la forma de representar la hora. En lugar de utilizar directamente valores de 0 a 23, utilizamos seno y coseno. Así, las 23:00 y las 00:00 quedan representadas como horas cercanas, algo que no sucede si utilizamos el número de hora directamente.

---

## 5. Modelos que probamos

Probamos diferentes modelos para comparar su comportamiento con las mismas variables y el mismo preprocesamiento.

También incluimos tres referencias (*baselines*) para tener una idea de qué tan buenos son realmente los resultados obtenidos.

| Modelo | Qué buscamos con él | Qué limitaciones esperábamos |
|---|---|---|
| Baseline mayoritaria | Tener una referencia sencilla: predecir siempre la clase más frecuente. | No aprende de ninguna variable. |
| Baseline estratificada | Generar predicciones aleatorias respetando la proporción de clases. | No utiliza información de las solicitudes. |
| Regresión logística | Comprobar si la mayor parte de la información puede aprovecharse con un modelo lineal. Es rápido y permite interpretar sus coeficientes. | Puede tener dificultades para representar relaciones complejas entre variables. |
| Bosque aleatorio | Identificar relaciones no lineales e interacciones entre variables. | Puede sobreajustarse y trabajar con muchas columnas *one-hot* puede dificultar su aprendizaje. |
| SVM (RBF) | Probar una frontera de clasificación no lineal. | Es sensible a sus hiperparámetros y puede tener un costo computacional elevado. |
| KNN | Comparar con un método basado en la similitud entre solicitudes. | Las distancias pueden ser poco representativas cuando hay muchas variables categóricas. |

Para cada modelo probamos diferentes hiperparámetros:

- **Regresión logística:** `C` = 0.01, 0.1, 1 y 10; con y sin `class_weight="balanced"`.
- **Bosque aleatorio:** 200 árboles, diferentes profundidades y tamaños mínimos de hoja.
- **SVM:** diferentes valores de `C` y `gamma`.
- **KNN:** 5, 15, 31 y 61 vecinos, utilizando pesos uniformes o por distancia.

En total evaluamos 31 configuraciones de modelos, además de las dos referencias, utilizando los mismos tres cortes temporales.

La implementación de los modelos y sus rejillas se encuentra en [`src/models.py`](src/models.py).

---

## 6. Cómo comparamos los resultados

Antes de revisar los resultados definimos que nuestra métrica principal sería **ROC-AUC**.

Elegimos esta métrica porque permite evaluar qué tan bien un modelo distingue entre las solicitudes que se cerrarán rápido y las que tardarán más, sin depender de un umbral específico de clasificación.

También nos pareció adecuada porque la proporción de cierres rápidos cambia entre los diferentes periodos de validación. En estas condiciones, utilizar únicamente *accuracy* podría dar una impresión incompleta del rendimiento.

Además de ROC-AUC, revisamos otras métricas para entender mejor el comportamiento de cada modelo:

- **F1 macro:** permite evaluar el equilibrio entre ambas clases.
- **Balanced accuracy:** considera el rendimiento en las dos clases.
- **Precision:** indica qué proporción de las predicciones positivas fueron correctas.
- **Recall:** indica cuántos de los cierres rápidos reales consiguió identificar.
- **Accuracy:** representa la proporción total de predicciones correctas.
- **Average precision:** complementa el análisis de la clasificación positiva.

Para elegir al ganador utilizamos el promedio de ROC-AUC de los tres cortes. En caso de resultados muy cercanos, también revisamos la desviación estándar entre ellos.

La prueba final se mantuvo separada durante todo este proceso. Una vez seleccionado el modelo, lo evaluamos una sola vez con los últimos siete días de enero.

---

## 7. Resultados obtenidos

### 7.1. Comparación de los modelos

Después de probar las diferentes configuraciones, estos fueron los mejores resultados de cada modelo:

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

Los resultados muestran que la regresión logística obtuvo el mejor ROC-AUC promedio, aunque el bosque aleatorio quedó bastante cerca.

Algo que nos llamó la atención fue que modelos más complejos, como SVM y KNN, no consiguieron superar a la regresión logística.

También destaca el resultado del baseline que utiliza únicamente el tipo de queja. Su rendimiento es bastante cercano al de los modelos entrenados con todas las variables, lo que nos da una pista sobre la importancia de `complaint_type` para este problema.

Hay que tener en cuenta que solamente utilizamos tres cortes de validación, por lo que las pequeñas diferencias entre modelos no necesariamente representan una ventaja significativa.

### 7.2. Resultados de la regresión logística en validación

El modelo seleccionado fue la regresión logística con `C = 10` y `class_weight = null`.

Estos fueron sus resultados en cada corte:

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

Los resultados se mantienen relativamente estables entre los tres periodos, aunque el recall presenta una variación mayor. Esto indica que el modelo no identifica la misma proporción de cierres rápidos en todos los cortes.

### 7.3. Evaluación final

Una vez seleccionado el modelo, realizamos la evaluación con los últimos siete días de enero, que no habían participado en la selección.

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

**Matriz de confusión** (clase positiva = se cierra en menos de 24 horas):

|  | Predicho ≥ 24 h (0) | Predicho < 24 h (1) |
|---|---|---|
| **Real ≥ 24 h (0)** | TN = 2399 | FP = 234 |
| **Real < 24 h (1)** | FN = 612 | TP = 2896 |
<!-- END:final_test -->

![Matriz de confusión](results/confusion_matrix.png)

El ROC-AUC pasó de 0.933 en validación a 0.939 en la prueba final, por lo que el modelo mantuvo un comportamiento similar en los datos que no había visto.

La accuracy sí bajó de 0.880 a 0.862, pero también cambió la proporción de solicitudes que cerraron en menos de 24 horas. Por eso es importante no interpretar esta diferencia de manera aislada.

### 7.4. ¿Qué significan los errores?

La matriz de confusión nos ayuda a entender qué tipo de equivocaciones comete el modelo.

En nuestro problema, la clase positiva significa que una solicitud se cerrará en menos de 24 horas.

| Resultado | Qué ocurrió | Consecuencia |
|---|---|---|
| TP | Predijo un cierre rápido y efectivamente ocurrió. | La predicción fue correcta. |
| TN | Predijo un cierre de 24 horas o más y efectivamente tardó ese tiempo. | Se puede anticipar una posible demora. |
| FP | Predijo un cierre rápido, pero la solicitud tardó 24 horas o más. | Se genera una expectativa de respuesta rápida que no se cumple. |
| FN | Predijo un cierre lento, pero la solicitud sí se resolvió rápidamente. | Se anticipa una demora que finalmente no ocurrió. |

En nuestros resultados obtuvimos 234 falsos positivos y 612 falsos negativos.

Esto significa que el modelo se equivocó más veces al anticipar una demora que al prometer un cierre rápido que no ocurrió.

Para nosotros, esto es relevante porque consideramos que los falsos positivos pueden tener una consecuencia más negativa para el ciudadano: generar una expectativa de resolución que finalmente no se cumple.

Por eso también prestamos atención a la *precision*. En este caso fue de 0.925, lo que significa que, de todas las solicitudes que el modelo clasificó como cierres rápidos, aproximadamente el 92.5 % realmente se cerraron antes de las 24 horas.

---

## 8. Conclusiones

Después de realizar los experimentos, podemos destacar varios puntos:

**1. La regresión logística fue nuestra mejor opción.**

Obtuvo el mayor ROC-AUC promedio en validación, con 0.933 ± 0.010. El bosque aleatorio quedó muy cerca, con 0.931, pero no consiguió superarla. La diferencia tampoco es demasiado grande, así que no podemos afirmar que exista una ventaja contundente.

**2. El tipo de queja tiene mucha importancia.**

Uno de los resultados más interesantes fue que el baseline que utiliza únicamente `complaint_type` alcanzó un ROC-AUC de 0.924. Esto indica que gran parte de la información necesaria para distinguir entre cierres rápidos y lentos ya se encuentra en el tipo de solicitud.

**3. El modelo mantuvo buenos resultados en la prueba final.**

En los últimos siete días de enero obtuvo un ROC-AUC de 0.939. Aunque la accuracy bajó un poco respecto a la validación, el rendimiento general se mantuvo. La referencia basada en el tipo de queja también presentó un comportamiento parecido.

**4. Los errores no tienen las mismas consecuencias.**

Obtuvimos más falsos negativos que falsos positivos: 612 frente a 234. Esto significa que el modelo tiende a anticipar algunas demoras que finalmente no ocurren. Consideramos que es preferible a generar demasiadas expectativas de cierre rápido que después no se cumplen.

**5. Los modelos más complejos no necesariamente dieron mejores resultados.**

Nuestra hipótesis inicial era que los modelos capaces de identificar relaciones más complejas podrían obtener mejores resultados. Sin embargo, la regresión logística consiguió superar ligeramente al bosque aleatorio y a la SVM, mientras que KNN quedó por debajo. Esto nos mostró que aumentar la complejidad del modelo no garantiza una mejora en las predicciones.

En general, los resultados fueron buenos para el alcance de este proyecto, aunque todavía hay aspectos que se podrían mejorar, especialmente la cantidad de variables utilizadas y la disponibilidad de datos de otros periodos.

---

## 9. Limitaciones y cosas que mejoraríamos

Aunque los resultados fueron buenos, hay varios aspectos que debemos considerar antes de pensar en utilizar este modelo en un escenario real.

- **Solo utilizamos enero de 2025.** Es un periodo bastante limitado y puede tener características particulares por Año Nuevo, el feriado del 20 de enero y las condiciones del invierno. No sabemos si el modelo se comportaría igual durante otros meses.

- **Trabajamos con una muestra del 10 %.** Además, descartamos las solicitudes que todavía no tenían `closed_date` y aquellas cuya duración era menor o igual a 150 segundos. Esto puede favorecer la proporción observada de cierres rápidos y limita lo que podemos afirmar sobre las solicitudes que siguen abiertas.

- **Utilizamos pocas variables.** Nos limitamos a cuatro variables categóricas y la información de fecha. Otras columnas disponibles al registrar una solicitud, como `agency`, `descriptor` o `incident_zip`, podrían aportar información adicional.

- **La validación tiene solamente tres cortes.** Aunque utilizamos una estrategia temporal para evitar fugas de información, contar con más periodos permitiría tener una evaluación más sólida y entender mejor cómo cambian los resultados con el tiempo.

Estos puntos serían nuestra principal referencia para continuar mejorando el proyecto.

---

## 10. Contribuciones del equipo

El proyecto se desarrolló entre los dos integrantes, con diferentes responsabilidades durante su implementación.

| Integrante | Commits | Líneas + | Líneas − | Archivos tocados |
|---|---:|---:|---:|---:|
| KaelMendoza | 6 | 1062 | 64 | 8 |
| Oliver | 2 | 1588 | 23 | 32 |

**Oliver Rodriguez Pinedo:** se encargó principalmente de la comparación de modelos, la implementación de los experimentos y la estructura general del proyecto.

**Dante Tlacaelel Mendoza Alcantar:** trabajó en el análisis de los resultados, las conclusiones y el desarrollo del dashboard web utilizando Streamlit.

---

## 11. Organización del repositorio

Esta es la estructura principal que utilizamos para organizar el proyecto:

```text
train.py                  # Ejecución del entrenamiento
src/config.py             # Parámetros y configuración
src/io.py                 # Descarga y carga de datos
src/target.py             # Construcción de P_24h y variables
src/preprocessor.py       # Preprocesamiento de los datos
src/validation.py         # Validación temporal y control de fugas
src/models.py             # Modelos y configuraciones
src/evaluation.py         # Evaluación y selección de modelos
src/report.py             # Generación de tablas y actualización del README
src/tracking.py           # Registro de experimentos con MLflow
scripts/                  # Scripts auxiliares
tests/test_validation.py  # Pruebas de validación
results/                  # Resultados de los experimentos
data/                     # Datos descargados
app.py                    # Dashboard de Streamlit
```

---

## 12. Registro de experimentos con MLflow (opcional)

También dejamos la posibilidad de utilizar MLflow para registrar y consultar los experimentos realizados.

Para activarlo, primero instalamos la dependencia:

```bash
uv sync --extra mlflow
```

O, si utilizamos pip:

```bash
pip install "mlflow>=3.0,<4"
```

Después ejecutamos:

```bash
python train.py --mlflow
```

Para consultar los experimentos desde la interfaz de MLflow:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Utilizamos SQLite para almacenar los registros, ya que MLflow 3.x no admite el almacenamiento basado únicamente en archivos locales que se utilizaba en versiones anteriores.

Durante la ejecución se crean `mlflow.db` y la carpeta `mlartifacts/`, ambas excluidas del versionamiento mediante `.gitignore`.

Se registra una ejecución por modelo con su mejor configuración y las métricas de cada corte. También se guarda una ejecución final (`FINAL_<modelo>`) con las métricas obtenidas en la prueba, los archivos generados en `results/` y el modelo entrenado.

Con esto podemos consultar los experimentos y comparar sus resultados sin depender únicamente de las tablas generadas en el README.