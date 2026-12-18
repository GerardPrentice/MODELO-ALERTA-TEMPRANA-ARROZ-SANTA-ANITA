"""
FASE 4: Contraste estadístico de las hipótesis (después de fijar los modelos)
=============================================================================
H1  Relación rezagos cruzados → alza     : razón de verosimilitudes (gl = 4), por variedad
H2  Precisión B > A (y > referencia)     : Q de Cochran + McNemar exacta unilateral
H3  Eficiencia B > A (Brier, sensibilidad): Wilcoxon de rangos con signo + Diebold–Mariano
Corrección de Holm para H1, H2, H3; tamaños de efecto e IC bootstrap por bloques.

Entradas: data/processed/dataset_semanal.csv, results/predicciones_test.csv
Salida  : results/contraste_hipotesis.json

USO:
    python phase4_contraste_estadistico.py
"""

import json
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.contingency_tables import cochrans_q, mcnemar
from statsmodels.stats.multitest import multipletests

CONFIG = json.load(open("config.json", encoding="utf-8"))
VARS = CONFIG["variedades"]
K = CONFIG["n_rezagos"]
ALPHA = CONFIG["alpha"]
rng = np.random.default_rng(CONFIG["seed"])


# ---------------------------------------------------------------- H1
def prueba_h1(df: pd.DataFrame) -> dict:
    """Logísticas anidadas sin regularización en entrenamiento.
    Especificación reducida: 4 rezagos propios + 4 rezagos del promedio de las
    otras tres variedades (pocos eventos por variable, Peduzzi et al., 1996)."""
    tr = df[df.particion == "train"]
    res = {}
    for v in VARS:
        d = tr.dropna(subset=[f"y_{v}"]).copy()
        otras = [w for w in VARS if w != v]
        for k in range(K):
            d[f"cruz_lag{k}"] = d[[f"r_{w}_lag{k}" for w in otras]].mean(axis=1)
        X0 = sm.add_constant(d[[f"r_{v}_lag{k}" for k in range(K)]])
        X1 = sm.add_constant(d[[f"r_{v}_lag{k}" for k in range(K)] + [f"cruz_lag{k}" for k in range(K)]])
        m0 = sm.Logit(d[f"y_{v}"], X0).fit(disp=0)
        m1 = sm.Logit(d[f"y_{v}"], X1).fit(disp=0)
        lr = 2 * (m1.llf - m0.llf)
        res[v] = {"LR": lr, "gl": K, "p": stats.chi2.sf(lr, K),
                  "delta_R2_McFadden": m1.prsquared - m0.prsquared,
                  "eventos": int(d[f"y_{v}"].sum())}
    p_holm = multipletests([r["p"] for r in res.values()], method="holm")[1]
    for v, p in zip(res, p_holm):
        res[v]["p_holm"] = p
    res["p_global"] = float(min(p_holm))
    return res


# ---------------------------------------------------------------- H2
def bootstrap_bloques(x: np.ndarray, B: int, L: int) -> np.ndarray:
    """Bootstrap de bloques móviles (Künsch, 1989) para la media de x."""
    n = len(x)
    inicios = np.arange(n - L + 1)
    medias = []
    for _ in range(B):
        idx = np.concatenate([np.arange(s, s + L) for s in rng.choice(inicios, n // L + 1)])[:n]
        medias.append(x[idx].mean())
    return np.array(medias)


def prueba_h2(pred: pd.DataFrame) -> dict:
    d = pred.dropna(subset=["acierto_A", "acierto_B", "acierto_REF"])
    a, b, ref = d.acierto_A.values, d.acierto_B.values, d.acierto_REF.values
    q = cochrans_q(np.column_stack([b, a, ref]))
    solo_b = int(((b == 1) & (a == 0)).sum())
    solo_a = int(((a == 1) & (b == 0)).sum())
    # McNemar exacta unilateral (B > A): binomial sobre las semanas discordantes
    p_unilateral = stats.binomtest(solo_b, solo_b + solo_a, 0.5, alternative="greater").pvalue
    pares = {
        "B_vs_REF": mcnemar([[0, int(((b == 1) & (ref == 0)).sum())],
                             [int(((ref == 1) & (b == 0)).sum()), 0]], exact=True).pvalue,
        "A_vs_REF": mcnemar([[0, int(((a == 1) & (ref == 0)).sum())],
                             [int(((ref == 1) & (a == 0)).sum()), 0]], exact=True).pvalue,
    }
    boot = bootstrap_bloques(b - a, CONFIG["bootstrap"]["B"], CONFIG["bootstrap"]["bloque_semanas"])
    dif_pp = 100 * (b.mean() - a.mean())
    return {
        "n_semanas": len(d), "precision": {"A": a.mean(), "B": b.mean(), "REF": ref.mean()},
        "cochran_q": float(q.statistic), "cochran_p": float(q.pvalue),
        "b_solo_B": solo_b, "c_solo_A": solo_a, "p": p_unilateral,
        "odds_ratio_pareada": solo_b / solo_a if solo_a else float("inf"),
        "dif_precision_pp": dif_pp,
        "IC95_dif_pp": list(100 * np.percentile(boot, [2.5, 97.5])),
        "relevante": dif_pp >= CONFIG["umbral_relevancia_pp"],
        "pares_vs_referencia_holm": dict(zip(pares, multipletests(list(pares.values()), method="holm")[1])),
    }


# ---------------------------------------------------------------- H3
def diebold_mariano(d: np.ndarray, h: int = 1) -> float:
    """Prueba DM unilateral (B mejor que A) con varianza tipo Newey-West."""
    n, dbar = len(d), d.mean()
    gamma = [np.sum((d[k:] - dbar) * (d[:n - k] - dbar)) / n for k in range(h)]
    var = (gamma[0] + 2 * sum(gamma[1:])) / n
    return stats.norm.cdf(dbar / np.sqrt(var))   # d = Brier_B - Brier_A < 0 favorece a B


def prueba_h3(pred: pd.DataFrame) -> dict:
    brier = {}
    for m in ["A", "B"]:
        brier[m] = np.mean([(pred[f"p_{m}_{v}"] - pred[f"y_{v}"]) ** 2 for v in VARS], axis=0)
    d = (brier["B"] - brier["A"])
    d = d[~np.isnan(d)]
    w = stats.wilcoxon(d, alternative="less")
    z = stats.norm.isf(w.pvalue)
    shapiro_p = stats.shapiro(d).pvalue
    eventos = sum(pred[f"y_{v}"].sum() for v in VARS)
    sens = {m: pred[f"acierto_{m}"].sum() / eventos for m in ["A", "B"]}
    return {
        "brier_medio": {m: float(np.nanmean(brier[m])) for m in brier},
        "wilcoxon_p": float(w.pvalue), "r_efecto": float(z / np.sqrt(len(d))),
        "t_pareada_p": float(stats.ttest_rel(brier["B"], brier["A"], alternative="less", nan_policy="omit").pvalue)
        if shapiro_p > ALPHA else None,
        "diebold_mariano_p": float(diebold_mariano(d)),
        "sensibilidad": sens, "p": float(w.pvalue),
    }


def main():
    df = pd.read_csv("data/processed/dataset_semanal.csv")
    pred = pd.read_csv("results/predicciones_test.csv")
    h1, h2, h3 = prueba_h1(df), prueba_h2(pred), prueba_h3(pred)

    p_holm = multipletests([h1["p_global"], h2["p"], h3["p"]], method="holm")[1]
    decision = {h: {"p_holm": float(p), "respaldada": bool(p < ALPHA)}
                for h, p in zip(["H1", "H2", "H3"], p_holm)}
    resultado = {"H1": h1, "H2": h2, "H3": h3, "decision_holm": decision}
    json.dump(resultado, open("results/contraste_hipotesis.json", "w"), indent=2, default=float)
    for h, r in decision.items():
        print(f"{h}: p ajustado = {r['p_holm']:.4f} → {'se respalda' if r['respaldada'] else 'no se respalda'}")


if __name__ == "__main__":
    main()
