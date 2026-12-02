"""Descarga (con caché local) y carga de las solicitudes NYC 311."""
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from src.config import API, CACHE, CAT_FEATURES, COLUMNS, NUM_FEATURES, QUERY, TARGET
from src.target import make_target


class Dataset:
    def __init__(self, cache: Path | str | None = None):
        self.cache = Path(cache) if cache else CACHE

    def load_data(self) -> dict:
        """Lee la caché local o descarga de Socrata (paginado, con reintentos)."""
        if self.cache.exists():
            try:
                payload = json.loads(self.cache.read_text(encoding="utf-8"))
            except UnicodeDecodeError:  # caché escrita antes con cp1252 (Windows)
                payload = json.loads(self.cache.read_text(encoding="cp1252"))
            if payload["query"] != QUERY or payload["api"] != API:
                raise ValueError("La caché no corresponde a esta consulta. "
                                 "Renómbrala para descargar de nuevo.")
            return payload

        session = requests.Session()
        session.mount("https://", HTTPAdapter(max_retries=Retry(
            total=3, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])))
        token = os.environ.get("SOCRATA_APP_TOKEN")
        if token:
            session.headers["X-App-Token"] = token

        rows = []
        for offset in range(0, 100_000, 5_000):
            response = session.get(API, params={**QUERY, "$limit": 5_000,
                                                "$offset": offset}, timeout=90)
            response.raise_for_status()
            page = response.json()
            if not isinstance(page, list):
                raise ValueError("Respuesta inesperada de Socrata.")
            rows.extend(page)
            if len(page) < 5_000:
                break
        else:
            raise ValueError("Se alcanzó el límite de seguridad; "
                             "no se guarda una muestra truncada.")
        if not rows:
            raise ValueError("La API no devolvió filas. Revisa la consulta.")

        payload = {"api": API, "query": QUERY,
                   "downloaded_at": datetime.now(timezone.utc).isoformat(), "rows": rows}
        self.cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.cache.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.cache)
        return payload

    def load_df(self) -> pd.DataFrame:
        payload = self.load_data()
        return pd.DataFrame(payload["rows"]).reindex(columns=COLUMNS)

    def load_df_target(self) -> pd.DataFrame:
        """DataFrame ordenado por fecha, con target, etiqueta-conocida-en y features."""
        return make_target(self.load_df())

    @staticmethod
    def split_xy(df: pd.DataFrame):
        return df[NUM_FEATURES + CAT_FEATURES], df[TARGET]
