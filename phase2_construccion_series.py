"""
FASE 2: Construcción de la serie semanal, rezagos, etiquetas y particiones
=========================================================================
Entrada: data/processed/cotizaciones_diarias.csv
Salida : data/processed/dataset_semanal.csv

Pasos:
  1. Deduplicar: un mismo día repetido en dos boletines cuenta una sola vez
     (se conserva la versión publicada primero, la disponible al corte).
  2. Promedio semanal de martes a lunes por variedad: P(v,t).
  3. Variación r(v,t) = 100 * (P(v,t) / P(v,t-1) - 1); sin unir semanas no contiguas.
  4. Rezagos t, t-1, t-2, t-3 propios y de las otras variedades.
  5. Partición cronológica 60/20/20 común a las cuatro variedades.
  6. Umbral q_v = percentil 90 en entrenamiento; Y(v,t+1) = 1 si r > 0 y r > q_v.

USO:
    python phase2_construccion_series.py
"""

import json
import numpy as np
import pandas as pd

CONFIG = json.load(open("config.json", encoding="utf-8"))
VARS = CONFIG["variedades"]
K = CONFIG["n_rezagos"]


def deduplicar(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values("fecha_publicacion")
    duplicados = df.duplicated(["fecha_precio", "variedad", "presentacion_kg"], keep="first")
    print(f"Duplicados eliminados: {duplicados.sum()}")
    return df[~duplicados]


def serie_semanal(df: pd.DataFrame) -> pd.DataFrame:
    df["fecha_precio"] = pd.to_datetime(df["fecha_precio"])
    df["fecha_publicacion"] = pd.to_datetime(df["fecha_publicacion"])
    # W-MON agrupa semanas que terminan el lunes (martes a lunes)
    sem = (df.groupby(["variedad", pd.Grouper(key="fecha_precio", freq="W-MON")])
             .agg(precio=("precio_saco", "mean"),
                  n_dias=("precio_saco", "size"),
                  ultima_publicacion=("fecha_publicacion", "max"))
             .reset_index().rename(columns={"fecha_precio": "semana"}))
    return sem.pivot(index="semana", columns="variedad", values=["precio", "ultima_publicacion"])


def variaciones_y_rezagos(piv: pd.DataFrame) -> pd.DataFrame:
    precio = piv["precio"]
    # Reindexar a semanas consecutivas: una semana ausente queda NaN (no cero)
    todas = pd.date_range(precio.index.min(), precio.index.max(), freq="W-MON")
    precio = precio.reindex(todas)
    r = 100 * (precio / precio.shift(1) - 1)
    X = pd.DataFrame(index=r.index)
    for v in VARS:
        for k in range(K):
            X[f"r_{v}_lag{k}"] = r[v].shift(k)
        X[f"r_{v}_next"] = r[v].shift(-1)           # desenlace de la semana t+1
    X["fecha_corte"] = X.index
    X["ultima_publicacion"] = piv["ultima_publicacion"].max(axis=1).reindex(todas)
    return X


def particionar(X: pd.DataFrame) -> pd.DataFrame:
    X = X.dropna(subset=[c for c in X.columns if "lag" in c])   # semanas elegibles
    n = len(X)
    n_tr = int(n * CONFIG["particion"]["train"])
    n_va = int(n * CONFIG["particion"]["val"])
    X["particion"] = ["train"] * n_tr + ["val"] * n_va + ["test"] * (n - n_tr - n_va)
    # Purga: la última semana de cada bloque necesita el precio del bloque siguiente
    for frontera in [n_tr - 1, n_tr + n_va - 1]:
        X.iloc[frontera, X.columns.get_loc("particion")] = "purgada"
    return X


def etiquetar(X: pd.DataFrame) -> pd.DataFrame:
    tr = X[X.particion == "train"]
    umbrales = {}
    for v in VARS:
        q = np.nanpercentile(tr[f"r_{v}_lag0"], CONFIG["percentil_alza"])
        umbrales[v] = q
        nxt = X[f"r_{v}_next"]
        X[f"y_{v}"] = np.where(nxt.isna(), np.nan, ((nxt > 0) & (nxt > q)).astype(float))
    json.dump(umbrales, open("results/umbrales_qv.json", "w"), indent=2)
    print("Umbrales q_v (percentil 90, entrenamiento):", umbrales)
    return X


def control_fuga(X: pd.DataFrame):
    """Ningún insumo puede haberse publicado después del corte de emisión."""
    tarde = X["ultima_publicacion"] > X["fecha_corte"] + pd.Timedelta(days=1)
    if tarde.any():
        print(f"ADVERTENCIA: {tarde.sum()} semanas usan datos publicados después del corte")


def main():
    df = pd.read_csv("data/processed/cotizaciones_diarias.csv")
    df = deduplicar(df)
    X = variaciones_y_rezagos(serie_semanal(df))
    X = etiquetar(particionar(X))
    control_fuga(X)
    X.to_csv("data/processed/dataset_semanal.csv", index=False)
    print(X["particion"].value_counts())


if __name__ == "__main__":
    main()
