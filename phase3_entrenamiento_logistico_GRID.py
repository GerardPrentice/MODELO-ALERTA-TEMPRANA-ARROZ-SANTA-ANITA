"""
FASE 3: Entrenamiento de los modelos A y B (regresión logística) con grid search
================================================================================
Modelo A: 4 rezagos propios de la variedad evaluada.
Modelo B: 16 rezagos (4 propios + 12 de las otras tres variedades).
Referencia: alerta la variedad con mayor variación en la semana recién cerrada.

- Regularización L2; C ∈ grid_C, elegido en validación por menor puntaje de Brier.
- Sin reponderación de clases (para conservar la calibración).
- El escalamiento se ajusta solo con entrenamiento.
- La partición de prueba se usa una sola vez, al final.

Entrada: data/processed/dataset_semanal.csv
Salida : results/predicciones_test.csv, results/hiperparametros.json

USO:
    python phase3_entrenamiento_logistico_GRID.py
"""

import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CONFIG = json.load(open("config.json", encoding="utf-8"))
VARS = CONFIG["variedades"]
K = CONFIG["n_rezagos"]


def columnas(modelo: str, v: str) -> list[str]:
    if modelo == "A":
        return [f"r_{v}_lag{k}" for k in range(K)]
    return [f"r_{w}_lag{k}" for w in VARS for k in range(K)]


def ajustar(X_tr, y_tr, C):
    clf = make_pipeline(StandardScaler(),
                        LogisticRegression(C=C, penalty="l2", max_iter=1000))
    return clf.fit(X_tr, y_tr)


def grid_search(df: pd.DataFrame, modelo: str, v: str):
    tr, va = df[df.particion == "train"], df[df.particion == "val"]
    cols, y = columnas(modelo, v), f"y_{v}"
    tr, va = tr.dropna(subset=[y]), va.dropna(subset=[y])
    resultados = []
    for C in CONFIG["grid_C"]:
        m = ajustar(tr[cols], tr[y], C)
        brier = brier_score_loss(va[y], m.predict_proba(va[cols])[:, 1])
        resultados.append({"C": C, "brier_val": brier})
    mejor = min(resultados, key=lambda r: r["brier_val"])
    modelo_final = ajustar(tr[cols], tr[y], mejor["C"])
    return modelo_final, mejor, resultados


def main():
    np.random.seed(CONFIG["seed"])
    df = pd.read_csv("data/processed/dataset_semanal.csv")
    te = df[df.particion == "test"].copy()

    hiper, salida = {}, pd.DataFrame({"fecha_corte": te["fecha_corte"]})
    for modelo in ["A", "B"]:
        for v in VARS:
            m, mejor, grid = grid_search(df, modelo, v)
            hiper[f"{modelo}_{v}"] = {"mejor": mejor, "grid": grid}
            salida[f"p_{modelo}_{v}"] = m.predict_proba(te[columnas(modelo, v)])[:, 1]
            print(f"Modelo {modelo} · {v}: C={mejor['C']}  Brier(val)={mejor['brier_val']:.4f}")

    for v in VARS:
        salida[f"y_{v}"] = te[f"y_{v}"].values
        salida[f"r_{v}_lag0"] = te[f"r_{v}_lag0"].values

    # Una alerta por semana: variedad de mayor probabilidad (empate → orden alfabético)
    orden = sorted(VARS)
    for modelo in ["A", "B"]:
        probs = salida[[f"p_{modelo}_{v}" for v in orden]].values
        salida[f"alerta_{modelo}"] = [orden[i] for i in probs.argmax(axis=1)]
    salida["alerta_REF"] = [orden[i] for i in salida[[f"r_{v}_lag0" for v in orden]].values.argmax(axis=1)]

    for m in ["A", "B", "REF"]:
        salida[f"acierto_{m}"] = [salida.loc[i, f"y_{a}"] for i, a in zip(salida.index, salida[f"alerta_{m}"])]

    salida.to_csv("results/predicciones_test.csv", index=False)
    json.dump(hiper, open("results/hiperparametros.json", "w"), indent=2)
    print(salida[[f"acierto_{m}" for m in ["A", "B", "REF"]]].mean().rename("precision"))


if __name__ == "__main__":
    main()
