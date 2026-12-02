"""Configuración central del experimento (todo lo "ajustable" vive aquí)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------- General
SEED = 42

# ------------------------------------------------------------------- API
API = "https://data.cityofnewyork.us/resource/erm2-nwe9.json"
COLUMNS = ["unique_key", "created_date", "closed_date", "complaint_type",
           "borough", "open_data_channel_type", "location_type"]
QUERY = {
    "$select": ",".join(COLUMNS),
    "$where": "created_date >= '2025-01-01T00:00:00' AND "
              "created_date < '2025-02-01T00:00:00' AND unique_key like '%0'",
    "$order": "created_date ASC, unique_key ASC",
}
# En el tema 05 la caché quedaba en src/data; aquí queda en <repo>/data
CACHE = ROOT / "data" / "nyc311_enero2025.json"
RESULTS_DIR = ROOT / "results"

# ---------------------------------------------------------------- Target
TARGET = "P_24h"
HORIZON_HOURS = 24          # P_24h = 1  <=>  closed_date - created_date < 24 h
MIN_DURATION_SECONDS = 150  # mismo filtro que en clase (cierres casi instantáneos)

# ------------------------------------------------------------- Variables
# Todas se conocen en el instante de registrar la solicitud.
CAT_FEATURES = ["complaint_type", "borough", "open_data_channel_type",
                "location_type", "weekday"]
NUM_FEATURES = ["hour_sin", "hour_cos"]   # hora codificada de forma cíclica
MIN_CATEGORY_FREQ = 10                    # categorías raras -> "infrecuente"

# ------------------------------------------------------ Validación temporal
TEST_DAYS = 7              # último bloque de días reservado (prueba final)
N_SPLITS = 3               # cortes de entrenamiento/validación
VAL_DAYS = 3               # días de cada bloque de validación
GAP_DAYS = 1               # hueco entre entrenamiento y validación (>= horizonte)
TRAIN_WINDOW_DAYS = 14     # ventana deslizante de entrenamiento (2 semanas)

# --------------------------------------------------------------- Selección
PRIMARY_METRIC = "roc_auc"   # definida ANTES de comparar modelos (ver README)

# ----------------------------------------------------------------- MLflow
# MLflow 3.x ya no acepta el almacenamiento por archivos (mlruns/): se usa SQLite.
# La ruta es relativa: ejecutar train.py y "mlflow ui" desde la raíz del repo.
MLFLOW_TRACKING_URL = "sqlite:///mlflow.db"
MLFLOW_EXPERIMENT_NAME = "nyc311_p24h"
