# NYC 311: ¿una solicitud se cerrará en menos de 24 horas?

**Proyecto final · Introducción a IA y ML**

**Equipo: Ceviche de coliflor**

| Integrante | Usuario de GitHub |
|---|---|
| Oliver O'Brian Rodriguez Pinedo | Azfanatic |
| Dante Tlacaelel Mendoza Alcantar | KaelMendoza |

---

## ¿De qué trata el proyecto?

En este proyecto buscamos responder una pregunta concreta: **cuando una
persona registra una solicitud al servicio 311 de Nueva York, ¿podemos
anticipar si se cerrará en menos de 24 horas?**

Para intentarlo, comparamos distintos modelos de clasificación. La idea
fue usar únicamente información que ya está disponible al momento de
registrar la solicitud, sin apoyarnos en datos que aparecen después,
como la fecha de cierre.

Los datos vienen de [NYC 311 Service Requests](https://data.cityofnewyork.us/resource/erm2-nwe9.json), la API
de NYC Open Data. Trabajamos con solicitudes creadas durante enero de
2025 y usamos una muestra aproximada del 10 % (`unique_key like '%0'`).
La consulta que utilizamos está en [`src/config.py`](src/config.py).

Las columnas descargadas fueron: `unique_key`, `created_date`,
`closed_date`, `complaint_type`, `borough`, `open_data_channel_type` y
`location_type`.

### Cómo definimos el objetivo

La variable que queremos predecir se llama `P_24h`. Se calcula a partir
del tiempo que pasa entre la creación y el cierre de una solicitud:

- Si se cierra en menos de 24 horas, `P_24h = 1` (cierre rápido).
- Si tarda 24 horas o más, `P_24h = 0` (cierre lento).
- Se excluyen los registros que todavía no tienen fecha de cierre y
  aquellos cuya duración es de 150 segundos o menos, o negativa.

Esta definición es la misma que usamos en clase y está implementada en
[`src/target.py`](src/target.py).

En esta ejecución obtuvimos los siguientes datos:

<!-- BEGIN:data_summary -->
- **Filas descargadas:** 34,812
- **Sin `closed_date`:** 273
- **Duración de 150 segundos o menos, o negativa:** 631
- **Filas utilizadas:** 33,908
- **Primera solicitud:** 2025-01-01 00:00:17
- **Última solicitud:** 2025-01-31 23:59:00
- **Proporción de solicitudes con `P_24h = 1`:** 56.6 %
<!-- END:data_summary -->

## Cómo ejecutar el proyecto

Se necesita Python 3.10 o una versión posterior. Las dependencias
principales son `numpy`, `pandas`, `scikit-learn`, `matplotlib`,
`requests` y `streamlit`. También se pueden instalar `mlflow` y `pytest`
si se quieren utilizar esas herramientas.

### Descargar el repositorio

```bash
git clone https://github.com/azfanatic/nyc311_p24h.git
cd nyc311_p24h
```

### Crear y activar el entorno virtual

En Windows PowerShell (por ejemplo, desde la terminal de VS Code):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

En macOS o Linux:

```bash
python -m venv .venv
source .venv/bin/activate
```

Después, instala las dependencias:

```bash
pip install -r requirements.txt
```

### Ejecutar el entrenamiento y el dashboard

Para entrenar y evaluar los modelos:

```bash
python train.py --update-readme
```

Para abrir el dashboard de Streamlit:

```bash
streamlit run app.py
```

El dashboard muestra los modelos evaluados, sus métricas, comparaciones
y gráficas. Para ejecutarlo, hay que estar en la carpeta raíz del
repositorio, donde se encuentra `app.py`.

### Sobre los datos y los resultados

Los datos no están incluidos en el repositorio. La primera vez,
`train.py` los descarga desde la API y los guarda en
`data/nyc311_enero2025.json`. En las siguientes ejecuciones utiliza ese
archivo como caché. También se puede configurar `SOCRATA_APP_TOKEN` para
evitar algunos límites de la API.

La semilla utilizada es `SEED = 42`, definida en
[`src/config.py`](src/config.py).

Algunas opciones disponibles para `train.py` son:

- `--quick`: utiliza rejillas de búsqueda más pequeñas; sirve para
  comprobar que el proyecto funciona, no para tomar los resultados
  como evaluación definitiva.
- `--mlflow`: registra el experimento en MLflow.
- `--update-readme`: actualiza las tablas de resultados dentro de este
  README.
- `--n-jobs N`: indica cuántos procesos utilizar.
- `--cache RUTA`: cambia la ubicación de la caché de datos.
- `--results-dir RUTA`: cambia la carpeta donde se guardan los
  resultados.

Los archivos generados se guardan en `results/`. Entre ellos están las
tablas en formato Markdown y CSV, `grid_results.csv`,
`confusion_matrix.png` y `chosen_model.json`.

Para ejecutar las pruebas de validación:

```bash
python tests/test_validation.py
```

## Cómo organizamos la evaluación

Como los datos tienen fechas, no usamos una división aleatoria
tradicional. Ordenamos las solicitudes por `created_date` y construimos
los cortes respetando el orden del tiempo. Así evitamos entrenar con
información del futuro para evaluar solicitudes anteriores.

La evaluación tiene dos partes:

1. **Validación:** usamos tres cortes temporales para comparar los
   modelos y elegir la mejor configuración.
2. **Prueba final:** reservamos los últimos siete días de enero. Este
   bloque no participa en la selección; se utiliza una sola vez para
   revisar cómo se comporta el modelo elegido con datos que no
   intervienen en el entrenamiento ni en la comparación.

La configuración de los cortes fue la siguiente:

| Parámetro | Valor | Motivo |
|---|---|---|
| Bloque de prueba | Últimos 7 días | Incluye una semana completa y se mantiene separado hasta la evaluación final. |
| Método | `TimeSeriesSplit` con `n_splits=3`, `test_size=3`, `gap=1` y `max_train_size=14` | Se aplica sobre días completos para que los periodos tengan una duración real y comparable. |
| Entrenamiento | 14 días | Se utiliza una ventana deslizante del mismo tamaño en los tres cortes. |
| Validación | 3 días por corte | Permite comparar tres periodos dentro del mes. |
| Hueco (`gap`) | 1 día | Evita entrenar con solicitudes cuya etiqueta todavía no se conocería al momento de hacer la predicción. |

Los periodos resultantes fueron:

<!-- BEGIN:folds -->
| Corte | Entrenamiento | n_train | % P24h train | Hueco | Evaluación | n_eval | % P24h eval | Filas en hueco | Sin etiqueta al corte (sin hueco) |
|---|---|---:|---:|---|---|---:|---:|---:|---:|
| Corte 1 | 2025-01-01 → 2025-01-14 | 17,464 | 61.3 | 2025-01-15 | 2025-01-16 → 2025-01-18 | 2,692 | 54.1 | 976 | 625 |
| Corte 2 | 2025-01-04 → 2025-01-17 | 16,848 | 59.4 | 2025-01-18 | 2025-01-19 → 2025-01-21 | 3,035 | 44.6 | 761 | 402 |
| Corte 3 | 2025-01-07 → 2025-01-20 | 15,473 | 57.3 | 2025-01-21 | 2025-01-22 → 2025-01-24 | 3,600 | 46.4 | 1,361 | 1,011 |
| Prueba final | 2025-01-10 → 2025-01-23 | 15,024 | 54.0 | 2025-01-24 | 2025-01-25 → 2025-01-31 | 6,141 | 57.1 | 1,194 | 842 |
<!-- END:folds -->

`% P24h` representa el porcentaje de solicitudes con `P_24h = 1`. Las
últimas dos columnas ayudan a revisar qué sucede con las solicitudes que
todavía no tendrían una etiqueta conocida al momento del corte.

## Qué información usamos

Una parte importante del trabajo fue cuidar que los modelos no
recibieran información que, en una situación real, todavía no estaría
disponible.

Por eso utilizamos únicamente:

- `complaint_type`
- `borough`
- `open_data_channel_type`
- `location_type`
- La hora de creación, representada mediante seno y coseno.
- El día de la semana, derivado de `created_date`.

No utilizamos `closed_date`, porque de ella sale la variable que
queremos predecir. Tampoco usamos `status`, `resolution_description` ni
`resolution_action_updated_date`, ya que son datos que aparecen después
de registrar la solicitud. Dejamos fuera `due_date` porque no podemos
asegurar en qué momento se asigna.

### Cómo evitamos entrenar con etiquetas que todavía no se conocen

La etiqueta de una solicitud no siempre se conoce inmediatamente:

- Si se cierra antes de cumplir 24 horas, se conoce cuando ocurre el
  cierre.
- Si sigue abierta al cumplir las 24 horas, en ese momento ya sabemos
  que pertenece a la clase de cierre lento.

Por eso calculamos
`label_known_at = min(closed_date, created_date + 24 h)`. Para entrenar
en cada corte, solo permitimos solicitudes cuya etiqueta ya se conocía
en ese momento.

El hueco de 24 horas es importante. Si entrenáramos hasta el mismo
instante en que comienza la validación, algunas solicitudes todavía no
tendrían etiqueta. Las que sí la tendrían serían, principalmente, las
que ya cerraron rápido, lo que introduciría un sesgo en el
entrenamiento.

La función `check_labels_known`, que está en
[`src/validation.py`](src/validation.py), comprueba que:

1. Las filas de entrenamiento y validación no se repitan.
2. Todas las filas de entrenamiento sean anteriores al corte.
3. La etiqueta de cada fila de entrenamiento ya se conozca en ese
   corte.
4. Cada solicitud de entrenamiento tenga al menos 24 horas de
   antigüedad al llegar al corte.

También incluimos una prueba que introduce una fuga de información a
propósito para comprobar que la validación la detecta. Se puede ejecutar
con `python tests/test_validation.py`.

### Preprocesamiento

El preprocesamiento se realiza dentro de un `Pipeline` y se ajusta
únicamente con los datos de entrenamiento de cada corte.

| Paso | Qué hacemos |
|---|---|
| Imputación numérica | Utilizamos la mediana. Las variables numéricas se derivan de `created_date`, que siempre está presente, así que no necesitamos un método más complejo. |
| Imputación categórica | Sustituimos los valores faltantes por `"sin_dato"`. |
| Codificación | Aplicamos `OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=10)` para agrupar categorías poco frecuentes y manejar categorías que no aparecieron durante el entrenamiento. |
| Escalado | Aplicamos `StandardScaler` a `hour_sin` y `hour_cos`. |

## Modelos que comparamos

Probamos modelos con distintas formas de aprender patrones. Todos utilizaron el mismo
preprocesamiento (salvo la referencia por tipo de queja, que solo usa `complaint_type`)
y se evaluaron con los mismos tres cortes temporales.

| Modelo | Configuraciones probadas | Ventaja esperada con estos datos | Limitación esperada |
|---|---|---|---|
| Referencia mayoritaria (`DummyClassifier`) | Sin hiperparámetros | Punto de partida: siempre predice la clase más común. | No usa ninguna variable. |
| Referencia estratificada | Sin hiperparámetros | Predice al azar conservando las proporciones de las clases (AUC ≈ 0.5). | No usa ninguna variable. |
| Referencia por tipo de queja | Suavizado = 10 (fijo) | Tabla de tasas de cierre rápido por `complaint_type`; mide cuánto se logra sin ninguna otra variable. | Ignora hora, día, borough y canal; no captura interacciones. |
| Regresión logística | `C` = 0.01, 0.1, 1, 10; `class_weight` = `None` o `balanced` | Esperábamos que buena parte de la señal estuviera en `complaint_type`, un efecto casi aditivo que un modelo lineal captura bien con muchas variables *dummy*; es rápida, estable e interpretable. | No modela interacciones (por ejemplo, tipo × hora × borough). |
| Bosque aleatorio | 200 árboles; `max_depth` = 8, 16 o `None`; `min_samples_leaf` = 1, 5 o 20 | Captura interacciones y relaciones no lineales sin necesidad de escalar; es robusto a categorías raras. | Con muchas columnas *one-hot* los árboles se fragmentan; con hojas pequeñas puede sobreajustar; no extrapola si el patrón cambia con el tiempo. |
| SVM (RBF) | `C` = 0.1, 1, 10; `gamma` = `scale` o 0.01 | Frontera de decisión no lineal flexible con decenas de miles de filas. | Costo cuadrático en el número de filas y alta sensibilidad a `C` y `gamma`; no entrega probabilidades nativas (el ROC-AUC usa `decision_function`). |
| KNN | `n_neighbors` = 5, 15, 31, 61; `weights` = `uniform` o `distance` | Sin supuestos; con variables casi todas categóricas equivale a estimar la tasa de cierre rápido por combinación de atributos. | Distancias poco informativas en espacio *one-hot* (muchos empates), sensible a la dimensión y lento al predecir. |

En total se evaluaron 31 configuraciones de modelos, además de las tres
referencias. Cada configuración pasó por los tres cortes de validación.

## Cómo elegimos al mejor modelo

Definimos **ROC-AUC** como la métrica principal antes de comparar los
resultados. Utilizamos su promedio en los tres cortes y, en caso de
empate, consideramos la desviación entre ellos.

Elegimos esta métrica porque permite evaluar qué tan bien ordena el
modelo las solicitudes de acuerdo con su probabilidad de pertenecer a
una clase, sin depender de un único umbral de decisión. Además, sirve
como referencia para comparar contra modelos aleatorios, cuyo resultado
suele estar cerca de 0.5.

También revisamos `f1_macro`, `balanced_accuracy`, `precision`,
`recall`, `accuracy` y `average_precision`. Estas métricas nos ayudan a
entender otros aspectos del rendimiento, pero no fueron el criterio
principal para elegir al ganador.

La prueba final se mantuvo separada durante la selección. Primero
elegimos el modelo con los resultados de validación y después lo
evaluamos una sola vez con los últimos siete días.

## Resultados

### Comparación de los modelos

La siguiente tabla muestra la mejor configuración encontrada para cada
modelo y sus resultados promedio en los tres cortes de validación.

<!-- BEGIN:model_comparison -->
| Modelo | Configuración | ROC-AUC corte 1 | ROC-AUC corte 2 | ROC-AUC corte 3 | ROC-AUC media ± std | F1 macro | Balanced accuracy | Precision | Recall | Accuracy |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| regresion_logistica | `{"C": 10, "class_weight": null}` | 0.945 | 0.921 | 0.933 | 0.933 ± 0.010 | 0.878 | 0.876 | 0.928 | 0.814 | 0.880 |
| bosque_aleatorio | `{"max_depth": null, "min_samples_leaf": 5, "n_estimators": 200}` | 0.945 | 0.919 | 0.930 | 0.931 ± 0.011 | 0.878 | 0.876 | 0.944 | 0.798 | 0.880 |
| baseline_tipo_queja | `(sin hiperparámetros)` | 0.943 | 0.906 | 0.924 | 0.924 ± 0.015 | 0.879 | 0.877 | 0.927 | 0.817 | 0.881 |
| svm_rbf | `{"C": 1, "gamma": "scale"}` | 0.937 | 0.907 | 0.923 | 0.922 ± 0.012 | 0.883 | 0.881 | 0.939 | 0.812 | 0.885 |
| knn | `{"n_neighbors": 31, "weights": "uniform"}` | 0.934 | 0.908 | 0.918 | 0.920 ± 0.011 | 0.859 | 0.859 | 0.890 | 0.810 | 0.861 |
| baseline_estratificada | `(sin hiperparámetros)` | 0.515 | 0.490 | 0.502 | 0.502 ± 0.010 | 0.497 | 0.502 | 0.486 | 0.589 | 0.501 |
| baseline_mayoritaria | `(sin hiperparámetros)` | 0.500 | 0.500 | 0.500 | 0.500 ± 0.000 | 0.326 | 0.500 | 0.484 | 1.000 | 0.484 |
<!-- END:model_comparison -->

La regresión logística obtuvo el ROC-AUC promedio más alto, con 0.933 ±
0.010. El bosque aleatorio quedó muy cerca, con 0.931 ± 0.011. La
diferencia es pequeña, así que no conviene interpretarla como una
ventaja enorme, especialmente porque solo contamos con tres cortes de
validación.

También destaca que la referencia basada únicamente en el tipo de queja
consiguió un ROC-AUC de 0.924. Esto sugiere que `complaint_type`
concentra buena parte de la información útil para esta predicción.

### Resultados del modelo elegido en validación

El modelo seleccionado fue la regresión logística con `C = 10` y
`class_weight = None`. Estos son sus resultados en cada corte:

<!-- BEGIN:chosen_per_fold -->
| Métrica | Corte 1 | Corte 2 | Corte 3 | Media | Desviación estándar |
|---|---:|---:|---:|---:|---:|
| ROC-AUC | 0.945 | 0.921 | 0.933 | 0.933 | 0.010 |
| Average precision | 0.953 | 0.927 | 0.941 | 0.940 | 0.011 |
| F1 macro | 0.887 | 0.868 | 0.879 | 0.878 | 0.008 |
| Balanced accuracy | 0.889 | 0.864 | 0.876 | 0.876 | 0.010 |
| Accuracy | 0.887 | 0.872 | 0.882 | 0.880 | 0.006 |
| Precision | 0.921 | 0.916 | 0.946 | 0.928 | 0.013 |
| Recall | 0.865 | 0.786 | 0.790 | 0.814 | 0.037 |
| F1 | 0.892 | 0.846 | 0.861 | 0.866 | 0.019 |
<!-- END:chosen_per_fold -->

### Prueba final

Después de elegir el modelo con la validación, lo evaluamos con las
6,141 solicitudes de los últimos siete días de enero. En ese bloque, el
57.1 % correspondía a cierres en menos de 24 horas.

<!-- BEGIN:final_test -->
**Modelo elegido:** `regresion_logistica` (`C = 10`, `class_weight = None`)

| Métrica | Regresión logística | Referencia mayoritaria | Referencia por tipo de queja |
|---|---:|---:|---:|
| ROC-AUC | 0.939 | 0.500 | 0.929 |
| Average precision | 0.956 | 0.571 | 0.946 |
| F1 macro | 0.861 | 0.364 | 0.862 |
| Balanced accuracy | 0.868 | 0.500 | 0.866 |
| Accuracy | 0.862 | 0.571 | 0.863 |
| Precision | 0.925 | 0.571 | 0.911 |
| Recall | 0.826 | 1.000 | 0.842 |
| F1 | 0.873 | 0.727 | 0.875 |
<!-- END:final_test -->

El ROC-AUC del modelo se mantuvo en 0.939, un resultado cercano al
obtenido durante la validación. La accuracy fue de 0.862, algo menor que
el 0.880 de validación. La referencia por tipo de queja también tuvo una
accuracy similar (0.863), por lo que el cambio parece estar relacionado
con las características de esa semana y no necesariamente con un
sobreajuste.

### Matriz de confusión

La matriz corresponde al modelo elegido. La clase positiva (`1`)
representa las solicitudes que se cerraron en menos de 24 horas.

![Matriz de confusión](results/confusion_matrix.png)

|  | Predicho: 24 h o más (0) | Predicho: menos de 24 h (1) |
|---|---:|---:|
| **Real: 24 h o más (0)** | TN = 2,399 | FP = 234 |
| **Real: menos de 24 h (1)** | FN = 612 | TP = 2,896 |

En este problema, los errores no tienen exactamente la misma
consecuencia:

- **Verdadero positivo (TP):** el modelo predijo un cierre rápido y la
  solicitud sí se cerró en menos de 24 horas.
- **Verdadero negativo (TN):** predijo un cierre de 24 horas o más y
  eso fue lo que ocurrió.
- **Falso positivo (FP):** predijo que la solicitud se cerraría
  rápido, pero tardó 24 horas o más. Es el error que consideramos más
  delicado, porque puede generar una expectativa que no se cumple.
- **Falso negativo (FN):** predijo que tardaría 24 horas o más, pero
  la solicitud se cerró antes. Puede generar una alerta innecesaria,
  aunque no implica una promesa de rapidez incumplida.

Por eso también prestamos atención a la precisión (`precision`): cuando
el modelo predice un cierre rápido, nos interesa saber con qué
frecuencia acierta. Si este modelo se utilizara en un escenario real, el
umbral de decisión podría ajustarse según el costo que la organización
asigne a cada tipo de error.

## Qué concluimos

La regresión logística fue el modelo ganador según el criterio que
definimos: obtuvo el ROC-AUC promedio más alto en validación, con 0.933
± 0.010. El bosque aleatorio quedó muy cerca, con 0.931, mientras que la
SVM obtuvo 0.922 y KNN 0.920.

La diferencia frente a los modelos más complejos fue pequeña. En cambio,
la mejora respecto a las referencias aleatorias fue considerable. Sin
embargo, la referencia que utiliza solamente el tipo de queja alcanzó
0.924 de ROC-AUC, así que parece que `complaint_type` ya contiene buena
parte de la señal que los modelos necesitan.

En la prueba final, la regresión logística obtuvo un ROC-AUC de 0.939.
El resultado se mantuvo en un nivel parecido al de validación, aunque la
accuracy bajó de 0.880 a 0.862. La referencia por tipo de queja también
presentó un comportamiento similar en esa semana.

En cuanto a los errores, hubo 612 falsos negativos y 234 falsos
positivos. Esto significa que el modelo fue más propenso a pronosticar
una demora cuando la solicitud terminó cerrándose rápido que a prometer
un cierre rápido que después no ocurrió. Para el planteamiento de
nuestro problema, ese comportamiento es preferible.

En general, los resultados apoyan nuestra hipótesis inicial: una parte
importante de la información se puede capturar con un modelo lineal y
añadir más complejidad no necesariamente mejora la predicción. Aun así,
las diferencias entre los primeros modelos son pequeñas y deben tomarse
con cautela.

## Limitaciones

Hay varios puntos que conviene tener presentes al interpretar los
resultados:

- **Solo usamos enero de 2025 y una muestra aproximada del 10 %.** Es
  un periodo corto y puede tener características particulares, como
  días festivos o condiciones propias del invierno. No podemos
  asegurar que los resultados se mantengan igual durante otros meses.
- **El target depende de información futura.** Para construirlo
  descartamos solicitudes que todavía no tenían `closed_date` al
  descargar los datos y también las que duraron 150 segundos o menos.
  Esto puede hacer que la proporción observada de cierres rápidos sea
  mayor que la real. Además, el filtro de duración no se puede aplicar
  de la misma forma al momento de hacer una predicción en vivo.
- **Usamos pocas variables.** Trabajamos con cuatro variables
  categóricas y características derivadas de la fecha. Otras variables
  que también están disponibles al registrar una solicitud, como
  `agency`, `descriptor` o `incident_zip`, podrían aportar información
  adicional. Para incluirlas habría que modificar la consulta y volver
  a descargar los datos.
- **La validación tiene solo tres cortes.** Cada uno cubre tres días,
  por lo que las métricas pueden variar bastante entre periodos. Sería
  conveniente repetir el experimento con más meses de información.

## Aportaciones de cada integrante

| Integrante | Commits | Líneas añadidas | Líneas eliminadas | Archivos modificados |
|---|---:|---:|---:|---:|
| KaelMendoza | 6 | 1,062 | 64 | 8 |
| Oliver | 2 | 1,588 | 23 | 32 |

Oliver trabajó en la comparación de modelos y en la estructura general
del proyecto.

Dante se encargó del análisis de resultados, las
conclusiones y el desarrollo del dashboard en Streamlit.

## Estructura del repositorio

```text
train.py                  # Punto de entrada del entrenamiento
app.py                    # Dashboard de Streamlit
src/config.py             # Parámetros de la API, variables y evaluación
src/io.py                 # Descarga, caché y lectura de datos
src/target.py             # Construcción de P_24h y variables disponibles al registrar
src/preprocessor.py       # Imputación, codificación y escalado
src/validation.py         # Cortes temporales y revisión de etiquetas
src/models.py             # Modelos y rejillas de hiperparámetros
src/evaluation.py         # Búsqueda, selección y prueba final
src/report.py             # Tablas de resultados y actualización del README
src/tracking.py           # Integración opcional con MLflow
scripts/                  # Datos sintéticos y tabla de contribuciones
tests/test_validation.py  # Pruebas para detectar fugas de información
data/                     # Datos descargados y caché
results/                  # Tablas, métricas y gráficas generadas
```

## MLflow (opcional)

También dejamos la posibilidad de registrar los experimentos con MLflow.
Para utilizarlo, instala la dependencia y ejecuta:

```bash
pip install "mlflow>=3.0,<4"
python train.py --mlflow
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Los comandos se ejecutan desde la raíz del repositorio. MLflow utiliza
SQLite para guardar el seguimiento de los experimentos; se crean
`mlflow.db` y la carpeta `mlartifacts/`, que no se versionan en Git.

Se registra una ejecución por modelo con su mejor configuración y las
métricas de cada corte. También se guarda una ejecución final con las
métricas de prueba, los artefactos de `results/` y el modelo entrenado.
