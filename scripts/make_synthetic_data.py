"""⚠️  DATOS SINTÉTICOS — SOLO PARA PROBAR QUE EL CÓDIGO CORRE.

Genera un JSON con el mismo formato que la caché de NYC 311 (mismas columnas y
mismo QUERY) pero con valores inventados. Los resultados obtenidos con él NO
significan nada y NO deben reportarse. Para el experimento real basta con
ejecutar ``python train.py`` (descarga los datos de la API oficial).

Uso:
    python scripts/make_synthetic_data.py --out data/synthetic.json
    python train.py --cache data/synthetic.json --results-dir results_prueba --quick

(Rutas relativas a la raíz del repo; funcionan igual en Windows, macOS y Linux.
 Usa "--results-dir results_prueba" para no sobrescribir los resultados reales.)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import API, QUERY  # noqa: E402

# tipo de queja -> (peso, mediana de horas hasta cerrar)
TYPES = {"Noise - Residential": (30, 4), "Illegal Parking": (25, 3), "Heat/Hot Water": (20, 40),
         "Blocked Driveway": (10, 2), "Street Condition": (6, 150), "Rodent": (4, 200),
         "Graffiti": (3, 400), "Water System": (6, 18), "Sanitation Condition": (6, 30),
         "Rare Type A": (0.02, 10), "Rare Type B": (0.02, 60)}


def make(n: int, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    names = list(TYPES)
    w = np.array([TYPES[t][0] for t in names], float)
    ctype = rng.choice(names, n, p=w / w.sum())
    med = np.array([TYPES[t][1] for t in ctype], float)
    created = np.datetime64("2025-01-01T00:00:00") + (rng.random(n) * 31 * 86400).astype("timedelta64[s]")
    hours = np.exp(np.log(med) + rng.normal(0, 1.1, n))
    hours *= np.where((created.astype("datetime64[h]").astype(int) % 24) > 18, 1.4, 1.0)
    closed = created + (hours * 3600).astype("timedelta64[s]")
    closed[rng.random(n) < 0.03] = np.datetime64("NaT", "s")      # sin cerrar
    short = rng.random(n) < 0.02                                   # cierres casi instantáneos
    closed[short] = created[short] + np.timedelta64(60, "s")
    borough = rng.choice(["BROOKLYN", "QUEENS", "MANHATTAN", "BRONX", "STATEN ISLAND", "Unspecified"], n,
                         p=[.3, .25, .2, .17, .05, .03])
    chan = rng.choice(["PHONE", "ONLINE", "MOBILE", "UNKNOWN", "OTHER"], n, p=[.3, .3, .3, .05, .05])
    loc = rng.choice(["Street/Sidewalk", "Residential Building", "Store/Commercial", None], n, p=[.4, .4, .1, .1])
    rows = []
    for i in range(n):
        r = {"unique_key": str(60000000 + 10 * i),
             "created_date": str(created[i]).replace("T", "T")[:23],
             "complaint_type": str(ctype[i]), "borough": str(borough[i]),
             "open_data_channel_type": str(chan[i])}
        if not np.isnat(closed[i]):
            r["closed_date"] = str(closed[i])[:23]
        if loc[i] is not None:
            r["location_type"] = str(loc[i])
        rows.append(r)
    rows.sort(key=lambda r: (r["created_date"], r["unique_key"]))
    return {"api": API, "query": QUERY, "downloaded_at": "SINTETICO", "rows": rows}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=9000)
    a = ap.parse_args()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(make(a.n), ensure_ascii=False), encoding="utf-8")
    print(f"Escrito {a.out} ({a.n} filas SINTÉTICAS)")
